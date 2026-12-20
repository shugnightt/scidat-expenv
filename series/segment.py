"""Reproducible, paired SaT segments from verified whole-article releases.

The split is made in Unicode offsets of the measured text. An article can stay
in the whole-text analysis when either member supplies no usable segment.
"""
import csv
import io
import json
import random
import re
import time
import zipfile
from bisect import bisect_right
from contextlib import contextmanager, nullcontext
from pathlib import Path

from measurement.engine import configuration, measure
from pipeline import profiling, segments
from pipeline.analysis import load_observations, validate
from pipeline.archive import MANIFEST
from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from pipeline.resources import resource_samples
from pipeline.segment_source import (Parent, check_receipt, digest, plain_path,
                                     unique_sources)
from transforms import shuffle
from transforms.lexical import word_spans


MINIMUM = 2000
SIDES = ("human", "generated")
FILES = ("plan", "ends", "parents", "links", "measurements", "parts")
SCHEMA = "scidat-paired-sat2000-v1"


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _seal(path, value):
    if path.exists():
        _check(canonical(read(path)) == canonical(value), f"Changed segment output: {path.name}")
    else:
        save(path, value)


def _batch(result, synthetic):
    """Bind all local inputs to the verified ZIP. Undo only local balancing."""
    run = identifier(result.parent.name)
    archive = result.parents[2] / "exports" / (run + ".zip")
    receipt = read(result.parent / "receipt.json")
    check_receipt(receipt, run)
    _check(read(archive.with_suffix(".receipt.json")) == receipt
           and archive.stat().st_size == receipt["size"] and filehash(archive) == receipt["sha256"],
           "Whole-article receipt mismatch")
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read(MANIFEST))
    _check(manifest["schema_version"] == 1 and manifest["run_id"] == run
           and len({f["path"] for f in manifest["files"]}) == len(manifest["files"]),
           "Unexpected archive manifest")
    parent = Parent(manifest, receipt, lambda name: plain_path(result, name).read_bytes())
    conditions = parent.conditions
    inputs = parent.json("input/manifest.json")
    cfg = conditions["settings"]
    method = parent.json("measurement-checkpoints/method.json")
    signature = digest(method)
    _check(conditions["synthetic"] is synthetic and method["mode"] == ("synthetic" if synthetic else "live")
           and digest(inputs) == conditions["dataset_manifest_sha256"]
           and digest(cfg) == conditions["settings_sha256"]
           and method["settings"] == configuration(cfg)
           and method["transformations"] == cfg["transforms"]
           and cfg["transforms"]["sat_model"] == segments.PROFILE, "Wrong parent protocol")
    sources = unique_sources(inputs["documents"])
    cohort = unique_sources(parent.json("cohort.json"))
    members = unique_sources(csv.DictReader(io.StringIO(
        parent.bytes("tables/memberships.csv").decode("utf-8-sig"), newline="")))
    _check(sources.keys() == cohort.keys() == members.keys(), "Different article rosters")
    _check(filehash(result / "measurements.json") == parent.files["measurements.json"]["sha256"],
           "Parent observations changed")
    roster, records = load_observations(result)
    _check(all(r["measurement_signature"] == signature for r in records.values()), "Parent method drift")
    eligible = []
    seen = set()
    for row in roster:
        sid = row["source_id"]
        src, c, saved = sources[sid], cohort[sid], members[sid]
        _check(src["sha256"] == c["source_sha256"] == saved["source_sha256"]
               and src["lang"] == c["lang"] == saved["lang"]
               and c["source_path"] == "input/" + src["path"]
               and all((row[k] or "") == saved[k] for k in
                       ("human_status", "generated_status", "status", "reason")),
               "Parent release membership changed")
        if c["status"] != "ok" or any(row[o + "_status"] != "ok" for o in SIDES):
            continue
        group = src.get("duplicate_group") or sid
        _check(group not in seen and c["article_sha256"] == saved["article_sha256"]
               and all(c[k]["finish_reason"] == "stop" and c[k]["status"] == "complete"
                       for k in ("summary_meta", "article_meta")), "Duplicate or incomplete parent")
        seen.add(group)
        pair = []
        for origin, prefix, chars in (("human", "source", "source_chars"),
                                      ("generated", "article", "generated_chars")):
            path, sha = c[prefix + "_path"], c[prefix + "_sha256"]
            data = parent.bytes(path)
            text = data.decode("utf-8")
            _check(hexdigest(data) == sha and len(text) == c[chars], "Parent text mismatch")
            doc = dict(parent_document_id=digest(["scidat-document-v1", run, sid, origin, sha]),
                       source_group_id=digest(["scidat-source-group-v1", group]), origin=origin,
                       source_id=sid, parent_run_id=run, label="human" if origin == "human" else "ai",
                       lang=c["lang"], article_path=path, article_sha256=sha, chars=len(text), bytes=len(data))
            pair.append((doc, text))
        eligible.append(pair)
    params = segments.parameters(synthetic, "cpu" if synthetic else cfg["measurement"]["device"])
    params.update(strict_min_chars=MINIMUM, cohort="eligible article pairs before local language balance")
    plan = dict(schema=SCHEMA, parent=parent.lineage, signature=signature, settings=cfg,
                parameters=params, driver_sha256=filehash(Path(__file__)), synthetic=synthetic,
                parent_ids=[p[0][0]["source_id"] for p in eligible],
                segmentation_id=digest([SCHEMA, run, params]))
    return plan, eligible


def _ends(path, plan, pairs):
    docs = {doc["parent_document_id"]: text for pair in pairs for doc, text in pair}
    if not path.exists():
        ends, runtime = {}, {}
        if docs:
            with segments.boundary_reader(plan["parameters"]) as (predict, runtime):
                for key, text in docs.items():
                    ends[key] = segments.confirmed_ends(text, predict(text))
        body = dict(ends=ends, runtime=runtime, plan_sha256=digest(plan))
        save(path, dict(body, sha256=digest(body)))
    body = read(path)
    sha = body.pop("sha256")
    _check(sha == digest(body) and body["plan_sha256"] == digest(plan)
           and body["ends"].keys() == docs.keys(), "Damaged sentence boundaries")
    return body["ends"]


def _cuts(text, ends):
    """Choose the first confirmed content end strictly beyond 2,000 characters."""
    ends = segments.confirmed_ends(text, ends)
    cuts = [0]
    for end in ends:
        if end - cuts[-1] > MINIMUM:
            _check(end == ends[bisect_right(ends, cuts[-1] + MINIMUM)], "Skipped boundary")
            cuts.append(end)
    _check(bisect_right(ends, cuts[-1] + MINIMUM) == len(ends), "Incomplete segmentation")
    return cuts


def _split(pairs, ends, segmentation_id):
    parents, links, samples = [], [], []
    for pair in pairs:
        cuts = [_cuts(text, ends[doc["parent_document_id"]]) for doc, text in pair]
        count = min(map(len, cuts)) - 1
        sid = pair[0][0]["source_id"]
        for (doc, text), positions in zip(pair, cuts, strict=True):
            kept = positions[count]
            parents.append(dict(doc, full_available=len(positions)-1, kept=count, kept_chars=kept,
                                discarded_chars=len(text)-kept, discarded_sha256=hexdigest(text[kept:].encode()),
                                available_offsets=positions))
        for ordinal in range(1, count+1):
            pair_id = digest(["scidat-segment-pair-v1", segmentation_id, sid, ordinal])
            for (doc, text), positions, origin in zip(pair, cuts, SIDES, strict=True):
                lo, hi = positions[ordinal-1:ordinal+1]
                body = text[lo:hi]
                data = body.encode()
                sha = hexdigest(data)
                segment_id = digest(["scidat-segment-v1", segmentation_id,
                                     doc["parent_document_id"], lo, hi, sha])
                _check(doc["origin"] == origin and doc["source_id"] == sid
                       and len(body) == hi-lo > MINIMUM, "Broken segment lineage")
                links.append(dict(segment_id=segment_id, pair_id=pair_id, parent_id=sid,
                                  parent_document_id=doc["parent_document_id"], parent_run_id=doc["parent_run_id"],
                                  source_group_id=doc["source_group_id"], lang=doc["lang"], origin=origin,
                                  ordinal=ordinal, start=lo, end=hi, chars=len(body), original_chars=len(text),
                                  words=len(re.findall(r"[^\W_]+", body)), bytes=len(data), sha256=sha))
                samples.append(dict(source_id=segment_id, origin=origin, lang=doc["lang"], text=body))
    _check(len({r["segment_id"] for r in links}) == len(samples) == sum(p["kept"] for p in parents),
           "Missing or duplicate segments")
    return parents, links, samples


def _changes(output, sample, row, cfg):
    """Reconstruct substitutions and the sentence permutation from saved evidence."""
    sig = identifier(row["transformation_signature"])
    raw = read(output / "transformations" / (sig + ".json"))
    sha = raw.pop("payload_sha256")
    text = sample["text"]
    _check(digest(raw) == sha and raw["signature"] == sig and raw["text_sha256"] == row["text_sha256"]
           and all(raw[k] == sample[k] for k in ("source_id", "origin", "lang")), "Transformation mismatch")
    trace = raw["perturbation_trace"]
    spans = list(word_spans(text))
    _check(raw["lexical_profile"] == "eligible_words_v1" and len(spans) == trace["N"] >= trace["A"]
           and len(trace["selected_positions"]) == len(trace["substitutions"]) == trace["k"]
           == trace["target_k"] == round(cfg["synonym_fraction"] * trace["A"])
           and trace["substitutions"] == raw["substitutions"]
           and row["perturbation_trace"] == {k: v for k, v in trace.items()
                                             if k not in ("selected_positions", "substitutions")},
           "Invalid substitution counts")
    cursor, chunks = 0, []
    for i, (lo, hi, new) in zip(trace["selected_positions"], trace["substitutions"], strict=True):
        _check(0 <= i < len(spans) and (lo, hi) == spans[i] and lo >= cursor
               and text[lo:hi] != new, "Invalid substitution")
        chunks.extend((text[cursor:lo], new))
        cursor = hi
    changed = "".join(chunks) + text[cursor:] if chunks else None
    permuted, slots, order = shuffle(text, raw["spans"], cfg["shuffle_fraction"],
                                     random.Random(raw["operation_seeds"]["reverse"]))
    moved = sum(i != j for i, j in enumerate(order))
    _check(slots == raw["selected_slots"] and order == raw["sentence_order"]
           and len(order) == raw["sentence_count"] and moved == raw["moved_slots"], "Invalid permutation")
    for name, value in (("perturbed", changed), ("shuffled", permuted)):
        _check(raw[name] == value and raw[name + "_sha256"] ==
               (hexdigest(value.encode()) if value is not None else None), "Transformation replay mismatch")
    return dict(N=trace["N"], A=trace["A"], k=trace["k"], sentences=len(order), moved=moved)


@contextmanager
def _gpu(synthetic):
    if synthetic:
        yield
        return
    import fcntl
    with (Path.home() / ".scidat-replay16-gpu.lock").open("a") as gpu:
        with profiling.span("segment.wait_gpu"):
            fcntl.flock(gpu.fileno(), fcntl.LOCK_EX)
        yield


def _compute(output, plan, pairs, complete):
    synthetic = plan["synthetic"]
    timing = {}
    stage = "wait_gpu"
    last = -float("inf")

    def progress(name, done=0, total=0, **details):
        nonlocal stage, last
        stage = name
        if time.monotonic() - last >= 30 or done == total:
            print("segments", output.name, name, done, total, details.get("operation", ""), flush=True)
            last = time.monotonic()

    folder = output / "profiling"
    profile = not complete and not profiling.enabled()
    start = time.perf_counter()
    with profiling.recording(folder) if profile else nullcontext() as rec:
        with resource_samples(rec, lambda: stage, not synthetic) if profile else nullcontext():
            with _gpu(synthetic) if pairs and not complete else nullcontext():
                tick = time.perf_counter()
                timing["gpu_wait_seconds"] = tick-start
                stage = "segmentation"
                with profiling.span("segment.cut"):
                    ends = _ends(output / "ends.json", plan, pairs)
                    parents, links, samples = _split(pairs, ends, plan["segmentation_id"])
                    _seal(output / "parents.json", parents)
                    _seal(output / "links.json", links)
                timing["segment_seconds"] = time.perf_counter()-tick
                tick = time.perf_counter()
                if complete:
                    records = read(output / "measurements.json")
                else:
                    with profiling.span("segment.measure"):
                        records = measure(samples, output, plan["settings"], progress=progress,
                                          synthetic=synthetic) if samples else []
                    _seal(output / "measurements.json", records)
                timing["measurement_seconds"] = time.perf_counter()-tick
    if profile:
        profiling.summarize(folder)
        profiling.render_profile(folder)
    if not complete:
        save(output / "timing.json", timing)
    return links, samples, records


def process(result: Path, output: Path, synthetic: bool = False, *, include_invalid: bool = False) -> list[dict]:
    """Return complete pairs, or all attempted pairs when auditing measurement exclusions."""
    result, output = Path(result).resolve(strict=True), Path(output).resolve()
    _check(not output.is_relative_to(result.parent) and not result.is_relative_to(output),
           "Segment output must be separate from the parent run")
    output.mkdir(parents=True, exist_ok=True)
    with lock(output / "compute.lock"):
        plan, pairs = _batch(result, synthetic)
        receipt = output / "run-receipt.json"
        complete = receipt.exists()
        if complete:
            saved = read(receipt)
            _check(saved["files"] == {k: filehash(output / (k + ".json")) for k in FILES},
                   "Damaged segment batch")
        _seal(output / "plan.json", plan)
        links, samples, records = _compute(output, plan, pairs, complete)
        prior = read(output / "parts.json") if complete else [None] * len(links)
        parts, selected = [], []
        for link, sample, row, old in zip(links, samples, records, prior, strict=True):
            _check(row["source_id"] == link["segment_id"] and row["origin"] == link["origin"]
                   and row["measurement_signature"] == plan["signature"], "Segment measurement drift")
            validate(row, dict(lang=link["lang"], source_sha256=link["sha256"], article_sha256=link["sha256"],
                               source_chars=link["chars"], generated_chars=link["chars"]))
            changes = old["changes"] if complete else _changes(output, sample, row, plan["settings"]["transforms"])
            parts.append(dict(segment_id=link["segment_id"], status=row["status"], reason=row["reason"],
                              changes=changes))
        accepted = 0
        for i in range(0, len(records), 2):
            valid = all(row["status"] == "ok" for row in records[i:i+2])
            accepted += int(valid)
            if valid or include_invalid:
                for j in (i, i+1):
                    link = links[j]
                    # Preserve the per-side measurement key for statistical indexing.
                    selected.append({**records[j], **link, **parts[j]["changes"], "source_id": link["pair_id"]})
        _seal(output / "parts.json", parts)
        _seal(receipt, dict(schema=SCHEMA, parent=plan["parent"], eligible_parents=len(pairs),
                            candidate_pairs=len(links)//2, accepted_pairs=accepted,
                            files={k: filehash(output / (k + ".json")) for k in FILES}))
        return selected
