"""Reuse a verified, frozen corpus with the parent run's generation evidence."""
import shutil
import zipfile

from .archive import MANIFEST
from .io import canonical, filehash, hexdigest, identifier, read, safe_parts


def parent_run(workspace, parent_id):
    directory = workspace / "runs" / identifier(parent_id)
    receipt = directory / "receipt.json"
    recorded = directory / MANIFEST
    if recorded.is_file():
        manifest = read(recorded)
    else:
        archive = workspace / "exports" / (parent_id + ".zip")
        if not receipt.is_file() or read(receipt)["sha256"] != filehash(archive):
            raise ValueError("Родительский запуск должен иметь проверенный архив или импорт")
        import json
        with zipfile.ZipFile(archive) as bundle:
            manifest = json.loads(bundle.read(MANIFEST))
    if manifest["run_id"] != parent_id:
        raise ValueError("Расходится ID родительского запуска")
    result = directory / "result"
    for item in manifest["files"]:
        path = result.joinpath(*safe_parts(item["path"]))
        if (not path.resolve().is_relative_to(result.resolve()) or path.is_symlink()
                or path.stat().st_size != item["size"] or filehash(path) != item["sha256"]):
            raise ValueError("Повреждён родительский результат: " + item["path"])
    source = read(result / "conditions.json")
    if source["run_id"] != parent_id:
        raise ValueError("Расходятся условия родительского запуска")
    lineage = dict(parent_run_id=parent_id, parent_manifest_sha256=hexdigest(canonical(manifest)),
                   parent_archive_sha256=read(receipt)["sha256"] if receipt.exists() else None,
                   parent_conditions_sha256=filehash(result / "conditions.json"))
    return result, manifest, source, lineage


def materialize(parent, manifest, result, aggregate):
    """Copy only immutable parent files needed by this variant, validating resumed copies."""
    for item in manifest["files"]:
        name = item["path"]
        relative = name
        if name == "conditions.json" or name.startswith("implementation/"):
            relative = "provenance/" + manifest["run_id"] + "/" + name
        elif name.startswith(("generation/", "corpus/", "provenance/")) or name == "cohort.json":
            pass
        elif aggregate and (name.startswith(("transformations/", "measurement-checkpoints/", "sentence-boundaries/"))
                            or name == "measurements.json"):
            pass
        else:
            continue
        dest = result / relative
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".partial")
            shutil.copyfile(parent / name, tmp)
            tmp.replace(dest)
        if filehash(dest) != item["sha256"]:
            raise ValueError(f"Изменён файл варианта {relative}")


def corpus_samples(result):
    samples = []
    for item in read(result / "cohort.json"):
        if item["status"] != "ok":
            continue
        for origin, field in (("human", "source"), ("generated", "article")):
            path = result.joinpath(*safe_parts(item[field + "_path"]))
            if not path.resolve().is_relative_to(result.resolve()) or filehash(path) != item[field + "_sha256"]:
                raise ValueError("Изменён текст корпуса " + item["source_id"])
            samples.append(dict(source_id=item["source_id"], lang=item["lang"], origin=origin,
                                text=path.read_bytes().decode("utf-8")))
    return samples
