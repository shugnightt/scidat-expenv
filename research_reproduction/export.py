"""Package and verify shareable research reports without the native input files."""
import argparse
import hashlib
import json
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from pipeline.io import canonical, filehash, identifier, lock, read, safe_parts, save
from .experiment import checked_config, frozen_summary


MANIFEST = "archive-manifest.json"
REQUIRED = {"config.json", "code.json", "summary.json", "report/index.html", "report/report-provenance.json"}


def verify(archive):
    with ZipFile(archive) as zipped:
        names = set()
        for item in zipped.infolist():
            safe_parts(item.filename)
            if item.filename.casefold() in names or item.is_dir() or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"Ambiguous ZIP member: {item.filename}")
            names.add(item.filename.casefold())
        manifest = json.loads(zipped.read(MANIFEST))
        identifier(manifest["run_id"])
        records = {record["path"]: record for record in manifest["files"]}
        if (manifest["schema_version"] != 1 or manifest["type"] != "research_reproduction"
                or len(records) != len(manifest["files"]) or not REQUIRED <= records.keys()
                or MANIFEST in records or set(zipped.namelist()) != records.keys() | {MANIFEST}):
            raise ValueError("Report archive inventory differs from its manifest")
        for name, record in records.items():
            with zipped.open(name) as stream:
                if (zipped.getinfo(name).file_size != record["size"]
                        or hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]):
                    raise ValueError(f"ZIP member failed integrity check: {name}")
        return manifest


@contextmanager
def verified_benchmark(archive, receipt_file):
    """Open one archive handle and verify its external receipt and frozen calculation inputs."""
    receipt = read(receipt_file)
    with archive.open("rb") as stream:
        if (receipt.get("state")!="verified_archive_ready" or archive.stat().st_size!=receipt.get("size")
                or hashlib.file_digest(stream,"sha256").hexdigest()!=receipt.get("sha256")):
            raise ValueError("Benchmark ZIP and external receipt do not match")
        stream.seek(0)
        manifest = verify(stream)
        if any(receipt.get(k)!=manifest[k] for k in ("run_id","git_head","pipeline_exit_code")):
            raise ValueError("Benchmark identity mismatch")
        stream.seek(0)
        with ZipFile(stream) as z:
            raw = z.read("summary.json")
            summary = json.loads(raw)
            unsigned = {k:v for k,v in summary.items() if k!="summary_sha256"}
            inputs = z.read("input-manifest.json")
            if (summary.get("schema")!=2 or hashlib.sha256(canonical(unsigned)).hexdigest()!=summary["summary_sha256"]
                    or hashlib.sha256(inputs).hexdigest()!=summary["input_manifest_sha256"]):
                raise ValueError("Damaged final benchmark summary or input manifest")
            signed = json.loads(inputs)
            if set(signed)!=set(summary["datasets"]):
                raise ValueError("Input and summary track sets differ")
            for slug,entry in summary["datasets"].items():
                identifier(slug)
                if signed[slug]!=entry.get("manifest_sha256"):
                    raise ValueError(f"{slug} manifest differs from benchmark input")
                if signed[slug] is not None:
                    track = json.loads(z.read(f"datasets/{slug}/manifest.json"))
                    unsigned = {k:v for k,v in track.items() if k!="manifest_sha256"}
                    if (hashlib.sha256(canonical(unsigned)).hexdigest()!=signed[slug] or track["manifest_sha256"]!=signed[slug]
                            or track["sample_sha256"]!=entry["sample_sha256"]):
                        raise ValueError(f"Damaged sample manifest for {slug}")
            yield z, receipt, summary, hashlib.sha256(raw).hexdigest()


def verified_documents(z, slug, entry):
    path = f"datasets/{identifier(slug)}/documents.jsonl"
    raw = z.read(path)
    if hashlib.sha256(raw).hexdigest() != entry["documents_sha256"]:
        raise ValueError(f"{slug} observations differ from benchmark summary")
    return [json.loads(line) for line in raw.splitlines()]


def _write(zipped, name, data):
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    zipped.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=3)


def build(run, destination, pipeline_exit_code):
    with lock(run / ".lock"):
        return _build_locked(run, destination, pipeline_exit_code)


def _build_locked(run, destination, pipeline_exit_code):
    root = run.resolve()
    run_id = identifier(root.name)
    checked_config(root)
    summary = frozen_summary(root)
    report_provenance = read(root / "report/report-provenance.json")
    if report_provenance["summary_sha256"] != filehash(root / "summary.json"):
        raise ValueError("The report and current summary belong to different runs or attempts")
    if report_provenance["config_sha256"] != filehash(root / "config.json"):
        raise ValueError("The report and current configuration do not match")

    names = REQUIRED | {name for name in ("environment.json", "measurement-status.json") if (root / name).is_file()}
    if summary.get("schema") == 2:
        if filehash(root/"input-manifest.json") != summary["input_manifest_sha256"]:
            raise ValueError("Benchmark input manifest differs from the frozen summary")
        names.add("input-manifest.json")
    names.update(path.relative_to(root).as_posix() for path in (root / "report").rglob("*")
                 if path.is_file() and path.suffix in {".html", ".csv", ".json", ".svg", ".md"})
    for slug, entry in summary["datasets"].items():
        directory = Path("datasets") / identifier(slug)
        names.update((directory / name).as_posix() for name in ("manifest.json", "prepare-status.json")
                     if (root / directory / name).is_file())
        if "documents_sha256" in entry:
            observations = directory / "documents.jsonl"
            if filehash(root / observations) != entry["documents_sha256"]:
                raise ValueError(f"Observations for {slug} differ from the frozen summary")
            names.add(observations.as_posix())
        for metric,expected in entry.get("observation_sha256",{}).items():
            path = directory/"observations"/(identifier(metric)+".jsonl")
            if filehash(root/path) != expected:
                raise ValueError(f"Detailed {metric} observations for {slug} differ from the frozen summary")
            names.add(path.as_posix())

    manifest = {"schema_version": 1, "type": "research_reproduction", "run_id": run_id,
                "git_head": summary["git_head"], "pipeline_exit_code": pipeline_exit_code, "files": []}
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        draft = Path(tmp) / "report.zip"
        with ZipFile(draft, "w") as zipped:
            for name in sorted(names):
                path = root.joinpath(*safe_parts(name))
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise ValueError(f"Unsafe report file: {name}")
                data = path.read_bytes()
                _write(zipped, name, data)
                manifest["files"].append({"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            _write(zipped, MANIFEST, canonical(manifest))
        verify(draft)
        receipt = {"state": "verified_archive_ready", "run_id": run_id, "git_head": summary["git_head"],
                   "pipeline_exit_code": pipeline_exit_code, "size": draft.stat().st_size, "sha256": filehash(draft)}
        draft.replace(destination)
    save(destination.with_suffix(".receipt.json"), receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("pipeline_exit_code", type=int, choices=(0, 2))
    args = parser.parse_args()
    print(json.dumps(build(args.run, args.archive, args.pipeline_exit_code), sort_keys=True))


if __name__ == "__main__":
    main()
