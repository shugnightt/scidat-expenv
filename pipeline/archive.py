import json
import re
from pathlib import Path
import stat
import tempfile
import zipfile
from time import perf_counter_ns

from .io import canonical, filehash, identifier, lock, read, safe_parts, save
from .report_charts import CHART_FILES

MANIFEST = "archive-manifest.json"


PROFILE_SUMMARIES = {'profiling/summary.json', 'profiling/summary.csv', 'profiling/report.html'}
RAW_PROFILE = re.compile(r'profiling/session-[0-9a-f]{32}[.]jsonl')
WINDOW_TIMINGS = re.compile(r'profiling/window-timings/(?:[a-zA-Z0-9_.-]+/)*[a-zA-Z0-9_.-]+[.]json')


def build(result, run_id, exports, *, timings=None):
    timings = {} if timings is None else timings
    pack_started = perf_counter_ns()
    exports.mkdir(parents=True, exist_ok=True)
    target = exports / (identifier(run_id) + ".zip")
    fixed = {"conditions.json", "execution.json", "input/manifest.json", "cohort.json", "measurements.json",
             "measurement-checkpoints/method.json", "report.html", "generation/snapshot.json",
             "target-comparison.json", "target-comparison.csv", *CHART_FILES}
    fixed.update("tables/" + s for s in ("summary.json", "summary.csv", "memberships.csv", "windows.csv",
                                         "histogram.csv", "documents.csv"))
    fixed.update("tables/" + name for name in ("distributions.json", "profile-summary.csv",
                 "profile-summary.json", "profile-memberships.csv", "profile-alignments.json",
                 "dose-analysis.json", "dose-documents.csv", "dose-report.html"))
    if read(result / 'conditions.json').get('profiling') is True:
        fixed.update(PROFILE_SUMMARIES)
        journals = {x.relative_to(result).as_posix() for x in (result / 'profiling').glob('session-*.jsonl')}
        if not journals or not all(RAW_PROFILE.fullmatch(x) for x in journals):
            raise ValueError('Missing or invalid profiling journals')
        fixed.update(journals)
        fixed.update(p.relative_to(result).as_posix() for p in (result / "profiling/window-timings").rglob("*.json"))
    for area in ("measurement-checkpoints", "provenance"):
        fixed.update(p.relative_to(result).as_posix() for p in (result / area).rglob("*") if p.is_file()
                     and not p.name.startswith(".") and p.suffix in (".py", ".json", ".sh", ".txt"))
    fixed.update(p.relative_to(result).as_posix() for p in (result / "sentence-boundaries").glob("*.json")
                 if re.fullmatch(r"[a-f0-9]{64}\.json", p.name))
    fixed.update("implementation/" + name for name in read(result / "conditions.json")["implementation"])
    fixed.update("input/" + s["path"] for s in read(result / "input/manifest.json")["documents"])
    fixed.update(s["article_path"] for s in read(result / "cohort.json") if s["article_path"])
    files = [result.joinpath(*safe_parts(name)) for name in sorted(fixed)]
    evidence = re.compile(r"(?:generation/(?:sessions/[a-f0-9]{32}|documents/[a-f0-9]{64}/"
                          r"(?:summary|opening|article)/(?:request|attempt-[0-9]{6,}))|transformations/[a-f0-9]{64})\.json")
    for area in ("generation", "transformations"):
        files.extend(p for p in sorted((result / area).rglob("*.json"))
                     if evidence.fullmatch(p.relative_to(result).as_posix()))
    records = []
    with tempfile.TemporaryDirectory(dir=exports) as tmp:
        draft = Path(tmp) / "archive.zip"
        with zipfile.ZipFile(draft, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for path in files:
                name = path.relative_to(result).as_posix()
                safe_parts(name)
                if path.is_symlink() or not path.resolve().is_relative_to(result.resolve()):
                    raise ValueError(f"Ссылка внутри результата {name}")
                z.write(path, name)
                records.append({"path": name, "size": path.stat().st_size, "sha256": filehash(path)})
            z.writestr(MANIFEST, canonical({"schema_version": 1, "run_id": run_id, "files": records}))
        timings['archive_pack_ns'] = perf_counter_ns() - pack_started
        verify_started = perf_counter_ns()
        with zipfile.ZipFile(draft) as z:
            verify(z)
        timings['archive_verify_ns'] = perf_counter_ns() - verify_started
        publish_started = perf_counter_ns()
        draft.replace(target)
        timings['archive_publish_ns'] = perf_counter_ns() - publish_started
    return target


def verify(z, out=None):
    infos = z.infolist()
    names = set()
    for entry in infos:
        safe_parts(entry.filename)
        name = entry.filename.casefold()
        if name in names or entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16):
            raise ValueError("Неоднозначный элемент архива")
        names.add(name)
    manifest = json.loads(z.read(MANIFEST))
    run_id = identifier(manifest["run_id"])
    if manifest.get("schema_version") != 1:
        raise ValueError("Неизвестная схема архива")
    expected = {item["path"]: item for item in manifest["files"]}
    if (len(expected) != len(manifest["files"]) or MANIFEST in expected
            or set(expected) | {MANIFEST} != set(z.namelist())
            or not {"conditions.json", "measurements.json", "report.html", "cohort.json", "tables/summary.json"} <= expected.keys()):
        raise ValueError("Состав архива расходится с манифестом")
    import hashlib
    conditions = json.loads(z.read('conditions.json'))
    mode = conditions.get('profiling')
    if 'profiling' in conditions and type(mode) is not bool:
        raise ValueError('Invalid profile flag')
    supplied = {name for name in expected if name.startswith('profiling/')}
    if mode is True:
        if not PROFILE_SUMMARIES <= supplied:
            raise ValueError('Missing profiling summaries')
        summary = json.loads(z.read('profiling/summary.json'))
        session_ids = [s['session_id'] for s in summary['sessions']]
        journals = {'profiling/session-' + sid + '.jsonl' for sid in session_ids}
        if (not journals or len(journals) != len(session_ids) or
                not all(RAW_PROFILE.fullmatch(name) for name in journals) or
                {name for name in supplied if not WINDOW_TIMINGS.fullmatch(name)} != PROFILE_SUMMARIES | journals):
            raise ValueError('Profiling journals do not match declared sessions')
    elif supplied:
        raise ValueError('Archive has undeclared profiling data')
    if conditions['run_id'] != run_id:
        raise ValueError("Идентификатор результата отличается от манифеста")
    for name, item in expected.items():
        if z.getinfo(name).file_size != item["size"]:
            raise ValueError(f"Неверный размер {name}")
        h = hashlib.sha256()
        with z.open(name) as src:
            if out is not None:
                dest = out.joinpath(*safe_parts(name))
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as dst:
                    while block := src.read(1024 * 1024):
                        dst.write(block)
                        h.update(block)
            else:
                while block := src.read(1024 * 1024):
                    h.update(block)
        if h.hexdigest() != item["sha256"]:
            raise ValueError(f"Неверная контрольная сумма {name}")
    return manifest


def import_confirmation(manifest, receipt):
    """Bind the files checked at import to the validated exterior receipt."""
    from .io import hexdigest
    return {"schema_version": 1, "boundary": "verified_receipt_import",
            "run_id": manifest["run_id"], "archive_sha256": receipt["sha256"],
            "archive_size": receipt["size"], "manifest_sha256": hexdigest(canonical(manifest)),
            "receipt_sha256": hexdigest(canonical(receipt))}


def import_run(path, runs):
    runs.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory(dir=runs) as tmp:
        incoming = Path(tmp) / "incoming"
        result = incoming / "result"
        manifest = verify(z, result)
        (incoming / MANIFEST).write_bytes(canonical(manifest))
        receipt_path = path.with_suffix(".receipt.json")
        receipt = None
        if receipt_path.is_file():
            receipt = read(receipt_path)
            if (receipt.get("boundary") != "verified_archive_ready" or receipt.get("run_id") != manifest["run_id"]
                    or type(receipt.get("size")) is not int or receipt["size"] != path.stat().st_size
                    or receipt.get("sha256") != filehash(path)):
                raise ValueError("Квитанция не соответствует итоговому архиву")
            save(incoming / "receipt.json", receipt)
            save(incoming / "import-verification.json", import_confirmation(manifest, receipt))
        dest = runs / manifest["run_id"]
        with lock(runs.parent / ".runtime" / ("import-" + dest.name + ".lock")):
            if dest.exists():
                old = dest / MANIFEST
                if old.is_file() and old.read_bytes() == canonical(manifest) and all(
                    (dest / "result" / r["path"]).is_file()
                    and filehash(dest / "result" / r["path"]) == r["sha256"] for r in manifest["files"]
                ):
                    if receipt is not None:
                        existing = dest / "receipt.json"
                        if existing.exists() and read(existing) != receipt:
                            raise ValueError("Локальная квитанция отличается от полученной")
                        save(existing, receipt)
                        save(dest / "import-verification.json", import_confirmation(manifest, receipt))
                    return dest
                raise FileExistsError(f"Идентификатор уже занят: {dest}")
            incoming.rename(dest)
        return dest
