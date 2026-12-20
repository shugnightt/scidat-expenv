"""Explicit, private checkpoint for a single study. No scheduler or model calls.

    python -m series.backup STUDY /private/daily.zip
    python -m series.backup --verify /private/daily.zip --sha256 HASH

This is a recovery copy, distinct from a run.py export. Keep the matching
Git revision and private source catalogue. Rebuild inputs by ID and verify
their SHA-256 against the saved manifests before replay. A transport attempt
marked started requires reconciliation. Never automatically resubmit it.
Recreate caches, missing measurements and plots, and issue fresh run receipts.
Original export receipts are provenance only. A matching environment and
resume checks are still required. Keep this archive outside Git.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import zipfile
from collections import Counter

from generation.records import digest, utc
from pipeline.io import canonical, filehash, hexdigest, identifier, safe_parts


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "private-checkpoint.json"
FORMAT = "scidat-private-v1"
SEGMENT_FILES = ("plan", "ends", "parents", "links", "measurements", "parts", "run-receipt")
SECRET = re.compile(rb'"(?:authorization|proxy-authorization|cookie|(?:llm[_-]?)?api[_-]?key|'
                    rb'password|(?:access|refresh|auth)[_-]?token|(?:client[_-]?)?secret|private[_-]?key)"\s*:', re.I)


class Changed(RuntimeError):
    """Concurrent write. Retry inventory rather than mixing two observations."""


def _signature(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected regular file: {path.name}")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _inventory(root, study):
    """Enumerate known artifacts only. Never recurse into an arbitrary directory."""
    paths, checked = {}, set()

    def directory_is_safe(p):
        if p not in checked:
            if p.resolve() != p:
                raise ValueError(f"Unsafe checkpoint directory: {p.name}")
            checked.add(p)

    def add(name, required=False):
        p = root / name
        directory_is_safe(p.parent)
        try:
            paths[name] = _signature(p)
        except FileNotFoundError:
            if required:
                raise

    def children(folder, pattern):
        directory = root / folder
        directory_is_safe(directory)
        if directory.is_dir():
            for p in directory.iterdir():
                if re.fullmatch(pattern, p.name):
                    yield folder + "/" + p.name

    base = f"studies/{identifier(study)}"
    add(base + "/plan.json", True)
    add(base + "/state.json", True)
    state = json.loads((root / base / "state.json").read_bytes())
    for name in ("selected.json", "finished.json", "reports/articles.json", "reports/segments.json",
                 "resources/passport.json", "resources/batches.json", "resources/live.json"):
        add(f"{base}/{name}")
    add(".runtime/server-requirements.lock")
    ids = set()
    for batch in state["batches"]:
        run = identifier(batch["id"])
        if run.casefold() in ids:
            raise ValueError("Duplicate batch ID")
        ids.add(run.casefold())
        done = batch["status"] == "done"
        add(f"{base}/verified/{run}.json", done)
        add(f"{base}/quality/{run}.json", done)
        add(f"{base}/observations/{run}.json", done)
        segment = f"{base}/segments/{run}"
        for key in SEGMENT_FILES:
            add(f"{segment}/{key}.json", done)
        add(f"{segment}/measurement-checkpoints/method.json")
        add(f"exports/{run}.receipt.json", done)
        directory = f"runs/{run}"
        add(directory + "/profiling-mode.json")
        for item in children(directory + "/timing", r"session-[0-9]{6,}\.json"):
            add(item)
        result = directory + "/result"
        for name in ("conditions.json", "input/manifest.json", "generation/snapshot.json",
                     "measurements.json", "cohort.json"):
            add(result + "/" + name, done)
        for name in ("execution.json", "measurement-checkpoints/method.json", "tables/summary.json",
                     "tables/memberships.csv", "profiling/summary.json"):
            add(result + "/" + name)
        # Whole-sentence matches in quality.audit use these exact spans.
        # The paired segment cut points alone cannot reproduce those checks.
        for item in children(result + "/sentence-boundaries", r"[a-f0-9]{64}\.json"):
            add(item)
        gen = result + "/generation"
        sessions = list(children(gen + "/sessions", r"[a-f0-9]{32}\.json"))
        if done and not sessions:
            raise ValueError(f"Missing generation session for {run}")
        for item in sessions:
            add(item)
        for doc in children(gen + "/documents", r"[a-f0-9]{64}"):
            for stage in ("summary", "article"):
                for item in children(doc + "/" + stage, r"(?:request|attempt-[0-9]{6,})\.json"):
                    add(item)
        if result + "/cohort.json" in paths:
            for row in json.loads((root / result / "cohort.json").read_bytes()):
                sid = identifier(row["source_id"])
                doc = gen + "/documents/" + hexdigest(sid.encode())
                stages = ["summary"]
                if row["article_path"] or (row.get("reason") or "").startswith("delivery_exhausted_article_"):
                    stages.append("article")
                for stage in stages:
                    if f"{doc}/{stage}/attempt-000001.json" not in paths:
                        raise ValueError(f"Missing {stage} evidence for {run}/{sid}")
                if row["article_path"]:
                    expected = "corpus/" + sid + ".txt"
                    if row["article_path"] != expected:
                        raise ValueError("Unexpected article path")
                    add(result + "/" + expected, True)
    return paths


def _read(path, signature):
    data = path.read_bytes()
    if _signature(path) != signature:
        raise Changed("File changed during checkpoint")
    key = os.environ.get("LLM_API_KEY", "").encode()
    if (len(key) >= 8 and key in data) or (path.suffix == ".json" and SECRET.search(data)):
        raise ValueError(f"Credential in checkpoint data: {path.name}")
    return data


def _capture(root, study):
    # Pin mutable records in memory. Heavy sealed measurements and attempts
    # with a final state can stream from disk after the cut. Only atomically
    # replaced JSON records are selected, never append-only log streams.
    before = _inventory(root, study)
    pinned = {}
    for name, sig in before.items():
        if (name.endswith(("/state.json", "/selected.json", "/finished.json"))
                or "/reports/" in name or "/sessions/" in name or "/timing/" in name
                or name.startswith(f"studies/{study}/resources/")):
            pinned[name] = _read(root / name, sig)
        elif (name.rsplit("/", 1)[-1].startswith("attempt-") and "/documents/" in name
              and name.split("/generation/", 1)[0] + "/cohort.json" not in before):
            data = _read(root / name, sig)
            if json.loads(data)["record"].get("state") == "started":
                pinned[name] = data
    cutoff = utc()
    if _inventory(root, study) != before:
        raise Changed("Study changed during checkpoint")
    return before, pinned, cutoff


def _write(root, study, draft):
    paths, pinned, cutoff = _capture(root, study)
    files, attempts, unresolved, expected = {}, Counter(), [], {}
    journals, articles = {}, 0
    with zipfile.ZipFile(draft, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, sig in sorted(paths.items()):
            data = pinned[name] if name in pinned else _read(root / name, sig)
            if "/result/sentence-boundaries/" in name:
                body = json.loads(data)
                checksum = body.pop("payload_sha256")
                filename = digest([body["method_sha256"], body["text_sha256"]]) + ".json"
                if digest(body) != checksum or name.rsplit("/", 1)[-1] != filename:
                    raise ValueError(f"Sentence checkpoint mismatch: {name}")
            if "/generation/documents/" in name or name.endswith("/generation/snapshot.json"):
                envelope = json.loads(data)
                row = envelope["record"]
                if digest(row) != envelope["sha256"]:
                    raise ValueError(f"Generation checkpoint hash mismatch: {name}")
                folder, filename = name.rsplit("/", 1)
                if filename.startswith("attempt-"):
                    prior, count, status = journals.get(folder, (row["stage_sha256"], 0, None))
                    if (folder + "/request.json" not in paths or filename != f"attempt-{count + 1:06d}.json"
                            or row["attempt"] != count + 1 or prior != row["stage_sha256"]
                            or status in ("started", "succeeded")):
                        raise ValueError(f"Unmatched generation attempt: {name}")
                    journals[folder] = prior, count + 1, row["state"]
                    attempts[row["state"]] += 1
                    if row["state"] == "started":
                        unresolved.append(name)
                elif filename == "request.json":
                    if (folder in journals and journals[folder][0] != row["stage_sha256"]
                            or name.split("/documents/")[0] + "/snapshot.json" not in paths):
                        raise ValueError(f"Unmatched generation request: {name}")
            if name.endswith("/cohort.json"):
                for row in json.loads(data):
                    if row["article_path"]:
                        expected[name.rsplit("/", 1)[0] + "/" + row["article_path"]] = row["article_sha256"]
                        articles += 1
            if name.endswith("/run-receipt.json"):
                refs = json.loads(data)["files"]
                if set(refs) != set(SEGMENT_FILES[:-1]):
                    raise ValueError("Incomplete segment receipt")
                for key, sha in refs.items():
                    expected[name.rsplit("/", 1)[0] + "/" + key + ".json"] = sha
            files[name] = {"size": len(data), "sha256": hexdigest(data)}
            archive.writestr(name, data)
        if any(path not in files or files[path]["sha256"] != sha for path, sha in expected.items()):
            raise ValueError("Generated article or segment checksum mismatch")
        info = dict(format=FORMAT, study=study, cutoff_utc=cutoff, files=files,
                    articles=articles, attempts=dict(attempts), unresolved=unresolved)
        archive.writestr(MANIFEST, canonical(info))


def verify(path, expected_sha256=None):
    """Read every member, verifying CRC, file size, SHA-256 and exact inventory."""
    path = Path(path)
    sha = filehash(path)
    if expected_sha256 is not None and sha != expected_sha256.lower():
        raise ValueError("Archive SHA-256 mismatch")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(name.casefold() for name in names)) != len(names):
            raise ValueError("Duplicate archive entry")
        meta = json.loads(archive.read(MANIFEST))
        files = meta.pop("files")
        prefix = "studies/" + identifier(meta["study"])
        if (meta["format"] != FORMAT or set(names) != {MANIFEST, *files}
                or not {prefix + "/plan.json", prefix + "/state.json"} <= files.keys()):
            raise ValueError("Invalid recovery manifest")
        for name, spec in files.items():
            safe_parts(name)
            entry = archive.getinfo(name)
            if stat.S_ISLNK(entry.external_attr >> 16) or entry.file_size != spec["size"]:
                raise ValueError(f"Invalid entry: {name}")
            with archive.open(entry) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
                    raise ValueError(f"Entry SHA-256 mismatch: {name}")
    return dict(meta, files=len(files), sha256=sha, size=path.stat().st_size)


def create(study, target, root=ROOT):
    """Publish only an internally verified checkpoint. Never overwrite an earlier copy."""
    root, target = Path(root).resolve(strict=True), Path(target).absolute()
    identifier(study)
    if target.suffix.lower() != ".zip":
        raise ValueError("Expected a .zip destination")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        draft = Path(tmp) / "checkpoint.zip"
        for turn in range(5):
            try:
                _write(root, study, draft)
                break
            except (Changed, FileNotFoundError):
                if turn == 4:
                    raise
        draft.chmod(0o600)
        summary = verify(draft)
        # Both operations fail if a target appeared during writing. POSIX
        # rename would replace it, while Windows rename is exclusive.
        if os.name == "nt":
            draft.rename(target)
        else:
            os.link(draft, target)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", nargs="?")
    cli.add_argument("path", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--sha256")
    args = cli.parse_args()
    if args.verify and not args.study:
        outcome = verify(args.path, args.sha256)
    elif not args.verify and args.study and not args.sha256:
        outcome = create(args.study, args.path)
    else:
        cli.error("Use STUDY FILE.zip or --verify FILE.zip [--sha256 HASH]")
    print(json.dumps(outcome, sort_keys=True))


if __name__ == "__main__":
    main()
