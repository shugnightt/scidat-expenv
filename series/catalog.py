"""Verify the filtered-v1 private corpus, then sample train papers without replacement.

The ZIP holds manifest.json and documents/<decimal>.txt for every original file.
Each per-file record binds raw bytes, the exact UTF-8 input to the generator
and a separate comparison key. Test flags, in order, are metadata test,
audit test and a known exact duplicate across splits. Publication keys are
opaque hashes. The number of files representing a work never affects its rank.

    python -m series.catalog install ARCHIVE DIRECTORY --sha256 HEX

The caller freezes the seed, chooses a prefix per language and records
assignments. Retrying or adding batches must not reshuffle an existing list.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from html.entities import html5
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile

from pipeline.io import canonical, identifier


_HEX = re.compile(r"[a-f0-9]{64}")
_ENTITY = re.compile(r"&(#(?:[0-9]+|[xX][0-9a-fA-F]+)|[A-Za-z][A-Za-z0-9]*);")
_LANGUAGES = ("ru", "en")
_RANK = "train-group-sha256-v1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(data):
    return sha256(data).hexdigest()


def _json(obj):
    return canonical(obj) + b"\n"


def _normalize(raw):
    """Reproduce the transformation of already screened, strictly valid input.

    Do not call html.unescape: it can repair malformed entities or turn numeric
    character references into different Unicode characters. Check the original
    screening pipeline's expected byte digest before using the result.
    """
    def decode(match):
        body = match[1]
        if body.startswith("#"):
            return chr(int(body[2:], 16) if body[1] in "xX" else int(body[1:]))
        value = html5.get(body + ";")
        _require(value is not None, "Unknown entity in screened text")
        return value

    text = raw.decode("utf-8")
    body = text.lstrip("\ufeff")
    decoded, count = _ENTITY.subn(decode, body)
    return " ".join(decoded.split()), dict(leading_bom_removed=len(text)-len(body), entities_decoded=count)


def _validated(row, raw):
    _require(len(raw) == row["raw_bytes"] and _digest(raw) == row["raw_sha256"],
             "Original digest mismatch: " + row["file"])
    text, changes = _normalize(raw)
    data = text.encode("utf-8")
    _require(text and len(text) == row["chars"] and _digest(data) == row["sha256"],
             "Normalized input mismatch: " + row["file"])
    key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    _require(_digest(key.encode()) == row["match_sha256"], "Comparison key mismatch: " + row["file"])
    return text, data, changes


def _check_manifest(manifest):
    _require(manifest["schema"] == "filtered-v1", "Unknown input format")
    rows, pool = manifest["documents"], manifest["pool"]
    _require(rows and len(rows) == pool["count"] == len({row["file"] for row in rows}),
             "Missing or duplicate original file")
    for r in rows:
        _require(re.fullmatch(r"[0-9]+\.txt", r["file"]) and re.fullmatch(r"[0-9]+", r["group"])
                 and r["lang"] in _LANGUAGES and re.fullmatch("[01]{3}", r["test_flags"])
                 and (r["publication"] is None or _HEX.fullmatch(r["publication"]))
                 and all(_HEX.fullmatch(r[k]) for k in ("raw_sha256", "sha256", "match_sha256"))
                 and type(r["raw_bytes"]) is int and 0 < r["raw_bytes"] <= 16 * 1024**2
                 and type(r["chars"]) is int and r["chars"] > 0, "Invalid file record")
    _require(Counter(r["lang"] for r in rows) == pool["languages"]
             and sum(r["raw_bytes"] for r in rows) == pool["pool_bytes"]
             and len({r["group"] for r in rows}) == pool["duplicate_groups"],
             "Inconsistent corpus totals")


def _families(rows):
    """Transitive closure includes aliases, even when they are not the chosen file."""
    parent = {}
    seen = {}

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for row in rows:
        group = row["group"]
        parent.setdefault(group, group)
        for field in ("publication", "raw_sha256", "match_sha256"):
            if row[field] is not None:
                other = seen.setdefault((field, row[field]), group)
                parent[find(group)] = find(other)
    members = defaultdict(list)
    for row in rows:
        members[find(row["group"])].append(row)
    for family in members.values():
        yield sorted(family, key=lambda r: (int(r["file"][:-4]), r["file"]))


def _index(rows, unsafe):
    train = {}
    excluded = Counter()
    for family in _families(rows):
        rep = family[0]
        if any(r["test_flags"] != "000" for r in family):
            excluded["protected"] += 1
            continue
        if any(r["lang"] != rep["lang"] for r in family):
            excluded["language_conflict"] += 1
            continue
        if rep["file"] in unsafe:
            excluded["reserved_source_tag"] += 1
            continue
        aliases = [{"file": a["file"], "duplicate_group": a["group"], "source_sha256": a["raw_sha256"]}
                   for a in family[1:]]
        train[rep["group"]] = {**rep, "group_aliases": aliases}
    for lang in _LANGUAGES:
        # Descriptive strata of the whole eligible pool. Never a sampling quota.
        ids = sorted((s for s in train if train[s]["lang"] == lang), key=lambda s: (train[s]["chars"], s))
        for pos, sid in enumerate(ids):
            train[sid]["quintile"] = 1 + 5 * pos // len(ids)
    return train, dict(excluded)


def _unpack(z, stage, archive_sha):
    names = z.namelist()
    _require(len(names) == len(set(names)) and "manifest.json" in names, "Ambiguous archive")
    _require(z.getinfo("manifest.json").file_size <= 128 * 1024**2, "Oversize manifest")
    data = z.read("manifest.json")
    manifest = json.loads(data)
    _check_manifest(manifest)
    rows = manifest["documents"]
    _require(set(names) == {"manifest.json"} | {"documents/" + r["file"] for r in rows},
             "Unexpected or missing ZIP members")
    (stage / "documents").mkdir()
    unsafe = set()
    for row in rows:
        name = "documents/" + row["file"]
        _require(z.getinfo(name).file_size == row["raw_bytes"], "Unexpected original size")
        raw = z.read(name)
        text, _, _ = _validated(row, raw)
        if re.search(r"</?source>", text, re.I):
            unsafe.add(row["file"])
        (stage / name).write_bytes(raw)
    train, excluded = _index(rows, unsafe)
    index = _json(dict(schema="train-index-v1", pool=manifest["pool"], normalization=manifest["normalization"],
                       train=train))
    receipt = dict(archive_sha256=archive_sha, manifest_sha256=_digest(data), index_sha256=_digest(index),
                   train=Counter(r["lang"] for r in train.values()), excluded=excluded,
                   originals=len(rows), initial_groups=manifest["pool"]["duplicate_groups"],
                   merged_groups=manifest["pool"]["duplicate_groups"]-len(train)-sum(excluded.values()))
    (stage / "manifest.json").write_bytes(data)
    (stage / "index.json").write_bytes(index)
    (stage / "receipt.json").write_bytes(_json(receipt))


def _read_index(dest):
    receipt = json.loads((dest / "receipt.json").read_bytes())
    data = (dest / "index.json").read_bytes()
    _require(_digest(data) == receipt["index_sha256"], "Installed train index changed")
    info = json.loads(data)
    _require(info["schema"] == "train-index-v1", "Unknown index format")
    return info, receipt


def install(archive: Path, dest: Path, *, expected_sha256=None) -> None:
    """Publish a complete validated copy atomically. A rerun verifies the same copy."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
        if expected_sha256 is not None:
            _require(expected_sha256 == digest, "Transfer digest mismatch")
        if dest.exists():
            _, receipt = _read_index(dest)
            _require(receipt["archive_sha256"] == digest, "Refusing to overwrite an existing corpus")
            data = (dest / "manifest.json").read_bytes()
            _require(_digest(data) == receipt["manifest_sha256"], "Installed manifest changed")
            for row in json.loads(data)["documents"]:
                _validated(row, (dest / "documents" / row["file"]).read_bytes())
            return
        f.seek(0)
        with TemporaryDirectory(dir=dest.parent) as tmp, ZipFile(f) as z:
            stage = Path(tmp) / "corpus"
            stage.mkdir(mode=0o700)
            _unpack(z, stage, digest)
            stage.rename(dest)


def ordered(dest: Path, seed: int) -> dict[str, list[str]]:
    """Versioned, deterministic pseudorandom order, independent of file order and multiplicity."""
    _require(type(seed) is int, "An integer sampling seed is required")
    train = _read_index(dest)[0]["train"]
    result = {}
    for lang in _LANGUAGES:
        ids = [sid for sid, row in train.items() if row["lang"] == lang]
        result[lang] = sorted(ids, key=lambda sid: (_digest(canonical([_RANK, seed, lang, sid])), sid))
    return result


def build(dest: Path, ids: list[str], output: Path) -> None:
    """Create one immutable run.py input. Existing batches must match byte for byte."""
    name = identifier(output.name)
    _require(ids and len(ids) == len(set(ids)), "Expected a nonempty list of distinct source IDs")
    info, receipt = _read_index(dest)
    payloads, docs = {}, []
    for sid in ids:
        r = info["train"].get(sid)
        _require(r and r["group"] == sid and r["test_flags"] == "000", "Unknown or protected input")
        source = dest / "documents" / r["file"]
        _require(not source.is_symlink() and source.resolve().parent == (dest / "documents").resolve(),
                 "Unexpected input path")
        raw = source.read_bytes()
        text, data, changes = _validated(r, raw)
        path = "texts/" + r["file"]
        payloads[path] = data
        docs.append(dict(source_id=sid, duplicate_group=sid, lang=r["lang"], is_test=False,
                         path=path, source_file=r["file"], source_sha256=r["raw_sha256"],
                         source_bytes=len(raw), source_chars=len(raw.decode()), group_aliases=r["group_aliases"],
                         sha256=r["sha256"], chars=len(text), bytes=len(data), words=len(text.split()),
                         normalization=changes, quintile=r["quintile"]))
    selection = dict(mode=_RANK, index_sha256=receipt["index_sha256"], reserved_test_split_excluded=True,
                     ordered_source_ids_sha256=_digest(canonical(ids)), strata_source="descriptive_train_only")
    manifest = dict(schema_version=1, dataset_id=name, pool=info["pool"], selection=selection,
                    normalization=info["normalization"], documents=docs, count=len(ids),
                    languages=Counter(d["lang"] for d in docs))
    payloads["manifest.json"] = _json(manifest)
    if output.exists():
        files = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
        _require(files == set(payloads) and all((output / k).read_bytes() == v for k,v in payloads.items()),
                 "Batch exists with different records")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / name
        stage.mkdir(mode=0o700)
        (stage / "texts").mkdir()
        for key, data in payloads.items():
            (stage / key).write_bytes(data)
        stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["install"])
    cli.add_argument("archive", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--sha256", required=True)
    args = cli.parse_args()
    install(args.archive, args.dest, expected_sha256=args.sha256)
    print((args.dest / "receipt.json").read_text(encoding="utf-8"))
