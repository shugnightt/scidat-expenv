import json
import re
from pathlib import Path
import stat
import tempfile
import zipfile

from .io import canonical, filehash, identifier, lock, read, safe_parts, save

MANIFEST = "archive-manifest.json"


def build(result, run_id, exports):
    exports.mkdir(parents=True, exist_ok=True)
    target = exports / (identifier(run_id) + ".zip")
    fixed = {"conditions.json", "execution.json", "input/manifest.json", "cohort.json", "measurements.json",
             "measurement-checkpoints/method.json", "report.html", "tts-distributions.svg", "generation/snapshot.json"}
    fixed.update("tables/" + s for s in ("summary.json", "summary.csv", "memberships.csv", "windows.csv",
                                         "histogram.csv", "documents.csv"))
    fixed.update("implementation/" + name for name in read(result / "conditions.json")["implementation"])
    fixed.update("input/" + s["path"] for s in read(result / "input/manifest.json")["documents"])
    fixed.update(s["article_path"] for s in read(result / "cohort.json") if s["article_path"])
    files = [result.joinpath(*safe_parts(name)) for name in sorted(fixed)]
    evidence = re.compile(r"(?:generation/(?:sessions/[a-f0-9]{32}|documents/[a-f0-9]{64}/"
                          r"(?:summary|article)/(?:request|attempt-[0-9]{6,}))|transformations/[a-f0-9]{64})\.json")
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
        with zipfile.ZipFile(draft) as z:
            verify(z)
        draft.replace(target)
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
    if json.loads(z.read("conditions.json"))["run_id"] != run_id:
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
            if (receipt.get("run_id") != manifest["run_id"] or receipt.get("size") != path.stat().st_size
                    or receipt.get("sha256") != filehash(path)):
                raise ValueError("Квитанция не соответствует итоговому архиву")
            save(incoming / "receipt.json", receipt)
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
                    return dest
                raise FileExistsError(f"Идентификатор уже занят: {dest}")
            incoming.rename(dest)
        return dest
