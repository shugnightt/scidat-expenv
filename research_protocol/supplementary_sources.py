"""Read supplementary English releases without assigning an official test split.

The readers preserve full strings, native document identities and source groups.
No downloads, sampling, deduplication or measurement. Exhaust the iterator to
validate the complete release. The optional audit dict records exclusions.
"""

import json
import stat
from collections import Counter
from hashlib import md5
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from pipeline.io import canonical, filehash, hexdigest
from research_reproduction import data_a, data_b


PAN_TOP = "pan24-generative-authorship-news"
PAN_MD5 = "47e17f58fd3509a4c649119ada3ae78e"  # Zenodo 10718757, bootstrap v1
GHOST_DOMAINS = ("essay", "reuter", "wp")
GHOST_ROLES = {"human": "human", "gpt": "machine"}
GHOST_SERVICE = {"logprobs", "prompts", "headlines", "readme", "license"}
M4_BLOOMZ_FIELDS = {
    "arxiv": ("abstract", "machine_text"), "peerread": ("human_reviews", "bloom_reviews"),
    "reddit": ("text", "machine_text"), "wikihow": ("text", "machine_text"),
    "wikipedia": ("text", "machine_text"),
}
M4_GENERATORS = ("bloomz", "chatgpt", "cohere", "davinci", "dolly")


def _doc(key, text, label, split, domain, generator, group):
    return data_b._record(key, text, label, "en", split, domain=domain, generator=generator,
                          source_group_id=group)


def _members(archive):
    """Validate identities before reading. Never extract archive members."""
    seen = set()
    for member in archive.infolist():
        name = member.filename
        if member.is_dir():
            continue
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or "\\" in name or name != path.as_posix()
                or stat.S_ISLNK(member.external_attr >> 16) or name in seen):
            raise ValueError(f"Unsafe or duplicate ZIP member: {name}")
        seen.add(name)
        yield path


def _ghost_paths(root):
    for domain in GHOST_DOMAINS:
        for role in GHOST_ROLES:
            folder = root / domain / role
            if folder.is_symlink() or folder.parent.is_symlink():
                raise ValueError("Linked Ghostbuster directory")
            for path in folder.glob("*/*.txt" if domain == "reuter" else "*.txt"):
                if path.is_file() and not (path.is_symlink() or path.parent.is_symlink()):
                    yield PurePosixPath(path.relative_to(root))


def _ghost_documents(paths, read, audit):
    # Match the authors' main loader. Recursive scans include headings and
    # log-probability traces that can look like generated articles.
    expected = {(d, r) for d in GHOST_DOMAINS for r in GHOST_ROLES}
    found = set()
    for path in sorted(paths):
        if path.suffix != ".txt" or len(path.parts) < 3:
            continue
        domain, role, *tail = path.parts
        if (domain, role) not in expected:
            continue
        if (len(tail) != (2 if domain == "reuter" else 1)
                or any(PurePosixPath(part).stem.lower() in GHOST_SERVICE
                       or part.lower().startswith("logprobs_") for part in tail)):
            audit["excluded_service_or_depth"] += 1
            continue
        text = read(path).decode("utf-8")
        if text.strip():
            found.add((domain, role))
        yield _doc(str(path), text, GHOST_ROLES[role], "unspecified", domain, role,
                   "/".join([domain, *tail]))
    if found != expected:
        raise ValueError(f"Missing Ghostbuster documents for {sorted(expected - found)}")


def _ghostbuster(root, audit):
    if root.is_dir() and any((root / d).is_dir() for d in GHOST_DOMAINS):
        yield from _ghost_documents(_ghost_paths(root), lambda p: (root / p).read_bytes(), audit)
        return
    archives = [root] if root.is_file() else list(root.glob("*.zip"))
    if len(archives) != 1:
        raise FileNotFoundError("Expected Ghostbuster data root or one codeload ZIP")
    with ZipFile(archives[0]) as archive:
        members = list(_members(archive))
        roots = {p.parts[0] for p in members}
        if len(roots) == 1 and next(iter(roots)).startswith("ghostbuster-data-"):
            prefix = PurePosixPath(next(iter(roots)))
        elif roots.issuperset(GHOST_DOMAINS):
            prefix = PurePosixPath()
        else:
            raise ValueError("Unexpected Ghostbuster archive layout")
        yield from _ghost_documents((p.relative_to(prefix) for p in members),
                                    lambda p: archive.read(str(prefix / p)), audit)


def _mgtbench(root, audit):
    # The native wide CSV carries a single original and several alternatives.
    observed = set()
    try:
        for row in data_a.iter_records("mgtbench", root):
            if row["text"].strip():
                observed.add((row["domain"], row["label"]))
            yield dict(row, source_group_id=row["id"].rsplit("/", 1)[0])
    except KeyError as exc:
        raise ValueError(f"Missing MGTBench column {exc}") from exc
    if len(observed) != 6:
        raise ValueError("MGTBench requires both classes in all three domains")


def _m4_files(root):
    folder = root / "data" if (root / "data").is_dir() else root
    expected = {(d, g) for d in M4_BLOOMZ_FIELDS for g in M4_GENERATORS}
    files = {}
    for path in folder.glob("*.jsonl"):
        domain, _, generator = path.stem.lower().partition("_")
        key = domain, "dolly" if generator == "dolly2" else generator
        if key in expected:
            if key in files:
                raise ValueError(f"Ambiguous M4 file variants for {key}")
            files[key] = path
    if files.keys() != expected:
        raise FileNotFoundError(f"Missing M4 files for {sorted(expected - files.keys())}")
    return sorted(files.items())


def _m4(root, audit):
    for (domain, generator), path in _m4_files(root):
        counts = Counter()
        with path.open(encoding="utf-8-sig") as stream:
            for i, line in enumerate(stream, 1):
                if not line.strip():
                    counts["blank_lines"] += 1
                    continue
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError(f"{path.name}:{i} requires a JSON object")
                fields = ("human_text", "machine_text")
                if generator == "bloomz" and not all(f in raw for f in fields):
                    fields = M4_BLOOMZ_FIELDS[domain]
                if not all(f in raw for f in fields):
                    counts["excluded_unrecognized_fields"] += 1
                    continue
                texts = {}
                for label, field in zip(("human", "machine"), fields, strict=True):
                    value = raw[field]
                    members = value if isinstance(value, list) else [value]
                    texts[label] = [(j, t) for j, t in enumerate(members, 1) if isinstance(t, str) and t.strip()]
                    counts[f"excluded_empty_or_nontext_{label}"] += len(members) - len(texts[label])
                if not all(texts.values()):
                    counts["excluded_missing_one_class"] += 1
                    continue
                # Lists of reviews describe one article. Their positions do not
                # specify paired texts. Other releases reuse humans across models.
                if fields == ("human_reviews", "bloom_reviews"):
                    if type(raw.get("id")) not in (int, str) or not str(raw["id"]).strip():
                        counts["excluded_missing_article_id"] += 1
                        continue
                    group = hexdigest(canonical(("m4-peerread-bloomz-article", raw["id"])))
                else:
                    hashes = sorted({hexdigest(t.encode()) for _, t in texts["human"]})
                    group = hexdigest(canonical(("m4-h-native", domain, hashes)))
                counts["valid_records"] += 1
                for label, members in texts.items():
                    for j, text in members:
                        yield _doc(f"{path.name}:{i}:{label}:{j}", text, label, "unspecified", domain,
                                   generator if label == "machine" else "human", group)
        audit[path.name] = dict(counts)
        if not counts["valid_records"]:
            raise ValueError(f"No valid M4 records in {path.name}")


def _pan24(root, audit):
    path = root if root.is_file() else root / (PAN_TOP + ".zip")
    digest = md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != PAN_MD5:
        raise ValueError("PAN24 bootstrap file disagrees with publisher's MD5")
    with ZipFile(path) as archive:
        for member in sorted(_members(archive)):
            if member.suffix != ".jsonl":
                continue
            model = member.stem
            if member == PurePosixPath(PAN_TOP, "human.jsonl"):
                label, prefixes = "human", {"human", "articles-cleaned-truncated"}
            elif member.parent == PurePosixPath(PAN_TOP, "machines"):
                label, prefixes = "machine", {model}
            else:
                raise ValueError(f"Unrecognized PAN24 member {member}")
            with archive.open(str(member)) as stream:
                for line in stream:
                    raw = json.loads(line)
                    key = raw["id"]
                    prefix, _, group = str(key).partition("/")
                    if prefix not in prefixes or not group.strip():
                        raise ValueError(f"PAN24 ID does not match {member}")
                    yield _doc(key, raw["text"], label, "bootstrap", "news", model, group)


def _dagpap22(root, audit):
    # "fake" includes alterations other than LLM generation. Preserve the
    # publisher's category and keep this train-only control separate.
    path = root / "train.csv"
    digest = filehash(path)
    for i, row in enumerate(data_b._table(path, ","), 1):
        if "text" not in row or row.get("fake", "").strip() not in ("0", "1"):
            raise ValueError(f"Missing text or invalid DAGPap22 fake flag in record {i}")
        if "id" in row:
            if not row["id"].strip():
                raise ValueError(f"Empty DAGPap22 id in record {i}")
            key = "train.csv:" + row["id"]
        else:
            key = f"train.csv:sha256:{digest}:row:{i}"
            audit["file_bound_ids"] += 1
        label = "human" if row["fake"].strip() == "0" else "machine"
        yield _doc(key, row["text"], label, "train", "scientific", "fake" if label == "machine" else "human", key)


READERS = {"ghostbuster": _ghostbuster, "mgtbench": _mgtbench, "m4": _m4, "pan24": _pan24, "dagpap22": _dagpap22}


def records(slug, root: Path, *, audit=None, retain_pan_slots=False):
    """Yield every admissible record, including same-text and same-group repeats."""
    if slug not in READERS:
        raise ValueError(f"Unsupported supplementary source: {slug}")
    counts = Counter()
    seen = set()
    try:
        for row in READERS[slug](Path(root), counts):
            if row["id"] in seen:
                raise ValueError(f"Duplicate document ID in {slug}")
            seen.add(row["id"])
            if not row["text"].strip():
                counts["excluded_empty_text"] += 1
                if slug == "pan24" and retain_pan_slots:
                    # Check all original slots before the draw, even when a model emitted no text.
                    yield row
                continue
            counts[row["label"]] += 1
            yield row
        if not counts["human"] or not counts["machine"]:
            raise ValueError(f"Missing class in {slug}")
    finally:
        if audit is not None:
            audit.update(counts)
