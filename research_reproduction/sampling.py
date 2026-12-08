"""Freeze a reproducible class-stratified test sample, independently of any metric."""
import hashlib
import json
import math
import random
import re
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

from pipeline.io import canonical, filehash, hexdigest, read, save, write_bytes

LABELS = ("human", "machine")


def catalog():
    from . import data_a, data_b
    return {**data_a.CATALOG, **data_b.CATALOG}


def stream_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
            except ValueError as exc:
                raise ValueError(f"{path.name}, line {line_no}: {exc}") from exc
            yield row


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(canonical(parts)).digest()[:8], "big")


class Statistics:
    def __init__(self):
        self.counts = {key: Counter() for key in ("label", "language", "split", "domain", "generator")}
        self.lengths = {label: Counter() for label in LABELS}
        self.word_totals = {label: [0, 0] for label in LABELS}

    def add(self, row):
        for field, counts in self.counts.items():
            counts[str(row.get(field) or "unknown")] += 1
        label = row["label"]
        self.lengths[label][len(row["text"])] += 1
        words = len(row["text"].split())
        self.word_totals[label][0] += words
        self.word_totals[label][1] += words * words

    def result(self):
        result = {"documents": sum(self.counts["label"].values()),
                  **{"by_" + field: dict(counts) for field, counts in self.counts.items()},
                  "characters": {}, "words": {}}
        for label, hist in self.lengths.items():
            n = sum(hist.values())
            total, squares = self.word_totals[label]
            avg = total / n if n else None
            result["words"][label] = {"mean": avg, "std": math.sqrt(max(0, squares/n - avg*avg)) if n else None}
            positions = [(n-1)//2, n//2]
            middle, count = [], 0
            for length, freq in sorted(hist.items()):
                middle.extend(length for pos in positions if count <= pos < count + freq)
                count += freq
            result["characters"][label] = {"mean": sum(k*v for k,v in hist.items()) / n if n else None,
                                           "median": sum(middle) / 2 if n else None}
        return result


def select(records, dataset, cfg, work):
    """Algorithm R per class. Final shuffle fixes an explicit within-class KL order."""
    limit = cfg["per_class"]
    rng = {label: random.Random(seed_for(cfg["seed"], dataset, label, "reservoir")) for label in LABELS}
    samples = {label: [] for label in LABELS}
    seen = Counter()
    full, sample = Statistics(), Statistics()
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        db = sqlite3.connect(Path(tmp) / "ids.sqlite3")
        try:
            db.execute("CREATE TABLE ids (split TEXT, id TEXT, PRIMARY KEY(split,id)) WITHOUT ROWID")
            for row in records:
                if not all(isinstance(row.get(k), str) and row[k] for k in ("id", "split", "language")):
                    raise ValueError("Missing id, split or language in source record")
                if row.get("label") not in LABELS or not isinstance(row.get("text"), str):
                    raise ValueError(f"Unknown class or invalid text for {row['id']}")
                try:
                    db.execute("INSERT INTO ids VALUES (?,?)", (row["split"], row["id"]))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"Repeated native ID in split {row['split']}: {row['id']}") from exc
                full.add(row)
                if row["split"] != cfg["split"]:
                    continue
                label = row["label"]
                seen[label] += 1
                if seen[label] <= limit:
                    samples[label].append(row)
                else:
                    j = rng[label].randrange(seen[label])
                    if j < limit:
                        samples[label][j] = row
        finally:
            db.close()
    issues = [f"Requested {limit} distinct {label} test documents, available {seen[label]}."
              for label in LABELS if seen[label] < limit]
    chosen = []
    if not issues:
        for label in LABELS:
            random.Random(seed_for(cfg["seed"], dataset, label, "order")).shuffle(samples[label])
            for rank, row in enumerate(samples[label]):
                sample.add(row)
                chosen.append({**row, "class_rank": rank, "order": len(chosen),
                               "text_sha256": hexdigest(row["text"].encode())})
    return chosen, {"source": full.result(), "sample": sample.result(),
                    "eligible_test": {label: seen[label] for label in LABELS}}, issues


def native_records(slug, root):
    from . import data_a, data_b
    adapter = data_a if slug in data_a.CATALOG else data_b
    yield from adapter.iter_records(slug, root)


def published_test(records, root, spec, digests):
    """Recover a missing partition only from an identified publisher ID list."""
    for key in ("file", "source_url", "revision", "sha256"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(f"published_test_membership requires {key}")
    if spec["file"] not in digests or digests[spec["file"]] != spec["sha256"]:
        raise ValueError("Published test membership file absent or SHA-256 mismatch")
    expected = {}
    for ref in stream_jsonl(root / spec["file"]):
        key = ref.get("id")
        if (not isinstance(key, str) or not key or key in expected or ref.get("label") not in LABELS
                or not re.fullmatch(r"[a-f0-9]{64}", str(ref.get("text_sha256", "")))):
            raise ValueError("Invalid or duplicate document in published test list")
        expected[key] = (ref["label"], ref["text_sha256"])
    if not expected:
        raise ValueError("Published test list is empty")
    matched = set()
    for row in records:
        if row["split"] == "test":
            raise ValueError("A native test already exists; omit published_test_membership")
        if row["id"] in expected:
            if row["split"] != "unspecified" or row["id"] in matched:
                raise ValueError(f"Published membership conflicts with native identity for {row['id']}")
            if (row["label"], hexdigest(row["text"].encode())) != expected[row["id"]]:
                raise ValueError(f"Published test text/label mismatch for {row['id']}")
            matched.add(row["id"])
            row = {**row, "native_split": row["split"], "split": "test"}
        yield row
    if len(matched) != len(expected):
        raise ValueError(f"{len(expected)-len(matched)} published test IDs absent from native data")


def inventory(root):
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file() and ".git" not in p.relative_to(root).parts
            and p.relative_to(root).parts[:2] != (".cache", "huggingface")}


def prepare_dataset(slug, root, dest, cfg):
    dest.mkdir(parents=True, exist_ok=True)
    if not (root / "source.json").is_file():
        raise FileNotFoundError(f"{root / 'source.json'} is required to identify the release and split")
    source = read(root / "source.json")
    for key in ("revision", "source_url", "scope", "split_evidence"):
        if not isinstance(source.get(key), str) or not source[key].strip():
            raise ValueError(f"source.json requires {key}")
    if source.get("dataset") != slug or source.get("format") != "native":
        raise ValueError("Dataset or format in source.json does not match the adapter")
    registered = catalog()[slug]
    if cfg.get("mode") == "research":
        if source["source_url"].rstrip("/") != registered["source"].rstrip("/"):
            raise ValueError(f"{slug}: source_url must identify the registered original source: {registered['source']}")
        revision = registered.get("revision") or ""
        if re.fullmatch(r"[a-fA-F0-9]{40}", revision) and source["revision"] != revision:
            raise ValueError(f"{slug}: expected pinned source revision {revision}")
    if not isinstance(source.get("complete_corpus"), bool):
        raise ValueError("source.json must declare complete_corpus true or false")
    original = inventory(root)
    digests = {name: filehash(root / name) for name in original}
    for name, expected_hash in source.get("expected_file_sha256", {}).items():
        if digests.get(name) != expected_hash or not re.fullmatch(r"[a-f0-9]{64}", str(expected_hash)):
            raise ValueError(f"{slug}: file does not match the declared release checksum: {name}")
    source_key = hexdigest(canonical(digests))
    if (dest / "manifest.json").is_file():
        old = checked_manifest(dest)
        if source_key != old["source_sha256"]:
            raise ValueError(f"Frozen source changed for {slug}. Use a new run ID")
        return old
    native = native_records(slug, root)
    if "published_test_membership" in source:
        native = published_test(native, root, source["published_test_membership"], digests)
    records, stats, issues = select(native, slug, cfg, dest)
    if original != inventory(root):
        raise ValueError(f"{slug}: source files changed during preparation")
    expected = registered.get("expected_splits", [])
    missing = sorted(set(expected) - stats["source"]["by_split"].keys())
    for split, expected_count in source.get("expected_split_counts", {}).items():
        if type(expected_count) is not int or expected_count != stats["source"]["by_split"].get(split):
            raise ValueError(f"{slug}: delivered count does not match the declared release count for {split}")
    if source["complete_corpus"] and missing:
        raise ValueError(f"Full corpus declared but missing partitions: {', '.join(missing)}")
    stats["source"]["complete_corpus"] = source["complete_corpus"]
    stats["source_scope"] = source["scope"]
    selected_file = dest / "sample.jsonl"
    write_bytes(selected_file, b"".join(canonical(row) + b"\n" for row in records))
    manifest = {"dataset": slug, "source": source, "source_files": digests, "source_sha256": source_key,
                "sample_sha256": filehash(selected_file), "seed": cfg["seed"], "per_class": cfg["per_class"],
                "split": cfg["split"], "selection": "class-wise reservoir R; independent class-order shuffle",
                "statistics": stats, "issues": issues, "status": "ineligible" if issues else "prepared",
                "documents": [{k: row[k] for k in ("id","label","language","split","order","class_rank","text_sha256")}
                              for row in records]}
    manifest["manifest_sha256"] = hexdigest(canonical(manifest))
    save(dest / "manifest.json", manifest)
    return manifest


def checked_manifest(dest):
    manifest = read(dest / "manifest.json")
    unsigned = {k:v for k,v in manifest.items() if k != "manifest_sha256"}
    if hexdigest(canonical(unsigned)) != manifest["manifest_sha256"]:
        raise ValueError(f"{dest.name}: frozen manifest failed SHA-256 verification")
    if filehash(dest / "sample.jsonl") != manifest["sample_sha256"]:
        raise ValueError(f"{dest.name}: frozen sample failed SHA-256 verification")
    return manifest
