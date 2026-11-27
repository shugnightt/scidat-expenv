"""One iteration, from immutable input to a verified ZIP."""
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path
import os
import platform
import subprocess
import zipfile

from generation.protocol import settings as generation_settings
from generation.runner import generate
from measurement.engine import configuration as measurement_settings, measure
from transforms.dictionaries import checked, FILES

from .archive import build, verify
from .io import canonical, filehash, hexdigest, identifier, lock, read, safe_parts, save, write_bytes
from .report import render
from .status import Status, utc

ROOT = Path(__file__).resolve().parents[1]


def settings(path):
    defaults = {k: read(ROOT / k / "defaults.json") for k in ("generation", "measurement", "transforms")}
    defaults["analysis"] = read(ROOT / "pipeline" / "analysis-defaults.json")
    defaults["generation"].setdefault("concurrency_reason", None)
    supplied = read(path) if path else {}
    for section, values in supplied.items():
        if section not in defaults or not isinstance(values, dict) or set(values) - defaults[section].keys():
            raise ValueError(f"Неизвестные настройки {section}")
        defaults[section].update(values)
    generation_settings(defaults["generation"])
    measurement_settings(defaults)
    a, t = defaults["analysis"], defaults["transforms"]
    import math
    if type(a["bins"]) != int or a["bins"] < 2 or any(
        not math.isfinite(a[k]) or a[k] <= 0 for k in ("pseudocount", "shuffle_epsilon")
    ):
        raise ValueError("Недопустимые параметры гистограммы или сглаживания")
    if type(t["sbd_timeout_seconds"]) != int or t["sbd_timeout_seconds"] <= 0:
        raise ValueError("Недопустимое время ожидания DeepPavlov")
    if type(t["seed"]) != int or any(not 0 <= t[k] <= 1 for k in ("shuffle_fraction", "synonym_fraction")):
        raise ValueError("Недопустимые параметры преобразований")
    return defaults


def sources_from(directory):
    directory = directory.resolve(strict=True)
    manifest = read(directory / "manifest.json")
    if manifest.get("schema_version") != 1 or not manifest.get("documents"):
        raise ValueError("Пустой пакет или неизвестная схема входного манифеста")
    identifier(manifest["dataset_id"])
    sources, ids, names = [], set(), set()
    for doc in manifest["documents"]:
        sid = identifier(doc["source_id"])
        name = doc["path"]
        path = directory.joinpath(*safe_parts(name))
        if (sid.casefold() in ids or name.casefold() in names or doc["lang"] not in ("ru", "en")
                or path.suffix.lower() != ".txt" or not path.resolve().is_relative_to(directory)):
            raise ValueError(f"Недопустимая запись пакета {sid}")
        data = path.read_bytes()
        if hexdigest(data) != doc["sha256"]:
            raise ValueError(f"Исходник {sid} отличается от манифеста")
        text = data.decode("utf-8")
        if not text.strip():
            raise ValueError(f"Пустой исходник {sid}")
        ids.add(sid.casefold())
        names.add(name.casefold())
        sources.append({**doc, "text": text})
    actual = {p.relative_to(directory).as_posix().casefold() for p in directory.rglob("*")
              if p.is_file() and p.suffix.lower() == ".txt"}
    if actual != names:
        raise ValueError("TXT-файлы пакета расходятся с манифестом")
    if manifest.get("count", len(sources)) != len(sources):
        raise ValueError("Число файлов отличается от манифеста")
    return manifest, sources


def implementation():
    files = [ROOT / "run.py", ROOT / "setup-server.sh", ROOT / "requirements.txt"]
    for name in ("generation", "measurement", "transforms", "pipeline", "prompts"):
        files.extend(p for p in sorted((ROOT / name).iterdir()) if p.is_file()
                     and p.suffix in (".py", ".json", ".txt") and not p.name.startswith("test_"))
    return {p.relative_to(ROOT).as_posix(): filehash(p) for p in files}


def conditions(run_id, manifest, cfg, synthetic):
    runtime = {"python": platform.python_version(), "system": platform.platform(),
               "packages": dict(sorted((d.metadata["Name"], d.version) for d in metadata.distributions()
                                       if d.metadata.get("Name")))}
    sbd = None
    if not synthetic:
        if not os.environ.get("LLM_API_KEY"):
            raise ValueError("Задайте LLM_API_KEY в окружении серверного процесса")
        for lang in {d["lang"] for d in manifest["documents"]}:
            checked(lang)
            if not (ROOT / ".runtime/sbd" / lang / "bin/python").is_file():
                raise ValueError("Выполните установку из transforms/INSTALL.md")
        # Validate provisioned asset bytes before spending production API requests.
        from transforms.provision import verify_install
        sbd = verify_install(ROOT / ".runtime/sbd")
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                      stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    return dict(schema_version=1, run_id=run_id, dataset_id=manifest["dataset_id"],
                dataset_manifest_sha256=hexdigest(canonical(manifest)), settings=cfg, synthetic=synthetic,
                implementation=implementation(), runtime=runtime, git_head=git, sbd=sbd,
                lexicons={} if synthetic else {k: {"file": x[0], "sha256": x[2]} for k,x in FILES.items()})


def frozen(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Условия запуска изменились ({path.name}). Используйте новый run_id.")
    else:
        save(path, obj)


def snapshot(result, cond, manifest, sources):
    frozen(result / "conditions.json", cond)
    frozen(result / "input/manifest.json", manifest)
    for key, expected in cond["implementation"].items():
        dest = result / "implementation" / key
        if not dest.exists():
            write_bytes(dest, (ROOT / key).read_bytes())
        if filehash(dest) != expected:
            raise ValueError("Изменился код " + key)
    for s in sources:
        path = result / "input" / s["path"]
        if not path.exists():
            write_bytes(path, s["text"].encode())
        if filehash(path) != s["sha256"]:
            raise ValueError(f"Повреждена копия исходника {s['source_id']}")


def corpus(result, sources, generated):
    if len(sources) != len(generated):
        raise ValueError("Число записей генерации отличается от числа исходников")
    by_id = {r["source_id"]: r for r in generated}
    cohort, samples = [], []
    for source in sources:
        sid, lang = source["source_id"], source["lang"]
        row = by_id[sid]
        if row["lang"] != lang or row["status"] not in ("ok", "excluded"):
            raise ValueError(f"Некорректная запись генерации {sid}")
        article = row["article"] or ""
        item = dict(source_id=sid, lang=lang, status=row["status"], reason=row["reason"],
                    source_chars=len(source["text"]), generated_chars=len(article),
                    source_path="input/" + source["path"], source_sha256=source["sha256"],
                    article_path=None, article_sha256=None, summary_chars=len(row["summary"] or ""),
                    summary_screening=row.get("summary_screening"))
        if row["status"] == "ok":
            name = "corpus/" + sid + ".txt"
            write_bytes(result / name, article.encode())
            item.update(article_path=name, article_sha256=hexdigest(article.encode()))
            for origin, text in (("human", source["text"]), ("generated", article)):
                samples.append(dict(source_id=sid, lang=lang, origin=origin, text=text))
        cohort.append(item)
    save(result / "cohort.json", cohort)
    return samples


def execute(args):
    run_id = identifier(args.run)
    workspace = args.workspace.resolve()
    directory = workspace / "runs" / run_id
    result = directory / "result"
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        locks.enter_context(lock(workspace / ".runtime" / (run_id + ".lock")))
        if not args.synthetic:
            # All checkouts under the same server account share the production quota.
            locks.enter_context(lock(Path.home() / ".cache/scidat/server-iteration.lock"))
        # Never overwrite a completed run's status following a mismatched resume.
        receipt = directory / "receipt.json"
        if (directory / "archive-manifest.json").exists():
            raise ValueError("Идентификатор принадлежит импортированной итерации")
        def announce(status):
            if getattr(args, "ticket", None):
                save(workspace / ".runtime/launch" / (identifier(args.ticket) + ".json"),
                     dict(status=status, pid=os.getpid(), run_id=run_id, updated_at=utc()))
        def inputs():
            cfg = settings(args.config)
            manifest, sources = sources_from(args.dataset)
            cond = conditions(run_id, manifest, cfg, args.synthetic)
            if (result / "conditions.json").exists():
                frozen(result / "conditions.json", cond)
            return cfg, manifest, sources, cond

        if receipt.exists():
            inputs()
            info = read(receipt)
            archive = workspace / "exports" / (run_id + ".zip")
            if filehash(archive) != info["sha256"]:
                raise ValueError("Итоговый архив отличается от квитанции")
            with zipfile.ZipFile(archive) as z:
                verify(z)
            announce("complete")
            return archive
        with Status(directory) as state:
            announce("running")
            state.progress("input")
            cfg, manifest, sources, cond = inputs()
            state.progress("input", 0, len(sources))
            snapshot(result, cond, manifest, sources)
            state.progress("input", len(sources), len(sources))
            generated = generate(sources, result / "generation", cfg["generation"],
                                 progress=state.progress, synthetic=args.synthetic)
            state.progress("corpus", 0, len(sources))
            samples = corpus(result, sources, generated)
            records = measure(samples, result, cfg, progress=state.progress, synthetic=args.synthetic)
            state.progress("validation", 0, len(samples))
            keys = {(r["source_id"], r["origin"]): r for r in records}
            if len(records) != len(samples) or len(keys) != len(records):
                raise ValueError("Количество завершённых измерений не совпадает с составом корпуса")
            for sample in samples:
                r = keys[(sample["source_id"], sample["origin"])]
                if r["text_sha256"] != hexdigest(sample["text"].encode()) or r["lang"] != sample["lang"]:
                    raise ValueError("Измерение относится к другому тексту")
            save(result / "measurements.json", records)
            from .analysis import analyze
            analyze(result, cfg)
            state.progress("report", 0, 1)
            render(result)
            state.progress("archive", 0, 1)
            if cond["implementation"] != implementation():
                raise ValueError("Во время итерации изменился исходный код или шаблон")
            execution = state.timeline("archive_start")
            save(result / "execution.json", {**execution, "synthetic": args.synthetic,
                                             "archive_started_at": execution["observed_until"]})
            target = build(result, run_id, workspace / "exports")
            # The ZIP is verified and atomically published when build returns. Its digest and final
            # duration belong in the external receipt. The immutable archive carries the earlier cutoff.
            finished = state.timeline("verified_archive_ready")
            data = {k: v for k, v in finished.items() if k != "sessions"}
            data.update(run_id=run_id, archive=target.name, sha256=filehash(target), size=target.stat().st_size,
                        completed_at=finished["observed_until"])
            save(workspace / "exports" / (run_id + ".receipt.json"), data)
            save(receipt, data)
            state.progress("archive", 1, 1)
            return target
