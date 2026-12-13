"""Compute whole-sentence checkpoints before archive closure without publishing them.

Production ZIP creation and segment verification stay independent. The final
reader can use the engine's previous directory ONLY if every parent, boundary,
residual, segment, label and hash matches the official release. An incomplete
or different cache is never a reason to omit an observation.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import sys
import time

from .assessment import ensure, pack, parts, report, segment_records, whole

AREA = "precompute-sat-v1"


def check_inputs(root, name, pilot):
    from pipeline.io import filehash, read
    from .priority_whole import PREFIX
    from .uncertainty import load
    directory = root / "lab/runs" / name / "result"
    cond = read(directory / "conditions.json")
    ensure(cond["run_id"] == name and not cond["synthetic"], "Unexpected parent")
    ensure(all(filehash(root / "code" / name / k) == h for k,h in cond["implementation"].items()),
           "Changed implementation")
    location = (root if pilot else root / PREFIX) / "assessment" / name / "whole"
    rows, ref = load(location)
    meta = {(r["source_id"], r["origin"]): r for r in rows}
    ensure(len(meta) == len(rows) and len(rows) == 2*ref["metrics"]["ALL"]["n"][0], "Whole size")
    manifest = read(directory / "input/manifest.json")
    inputs = {x["source_id"]: x for x in manifest["documents"]}
    cohort = {d["source_id"]: d for d in read(directory / "cohort.json")}
    ensure(len(inputs) == len(cohort) and set(inputs) == set(cohort), "Inputs differ")
    return directory, cond["settings"], inputs, cohort, meta, ref["observations_sha256"]


def build(root, name, pilot, folder):
    from pipeline.io import filehash, hexdigest, safe_parts
    from pipeline.segment_source import digest
    from pipeline.segments import parameters, boundary_reader, segment_document, segment_record
    from .replication import seal
    directory, cfg, inputs, cohort, meta, identity = check_inputs(root, name, pilot)
    unique = sorted({i for i, o in meta})
    release = name + "-gt5000-sat-v1"
    params = parameters(False, "cuda")
    parents, links, pieces = {}, [], []
    with boundary_reader(params) as (predict, runtime):
        for pos, sid in enumerate(unique, 1):
            d = cohort[sid]
            group = inputs[sid]["duplicate_group"]
            ensure(d["status"] == "ok" and not d["reason"] and group, "Unconfirmed source")
            for origin, label, prefix in (("human", "human", "source"), ("generated", "ai", "article")):
                entry = meta[sid,origin]
                path = d[prefix + "_path"]
                data = directory.joinpath(*safe_parts(path)).read_bytes()
                text = data.decode("utf-8")
                sha = hexdigest(data)
                ensure(d[prefix+"_sha256"] == entry["text_sha256"] == sha and
                       entry["lang"] == d["lang"] == inputs[sid]["lang"], "Changed body")
                key = digest(["scidat-document-v1", name, sid, origin, sha])
                doc = dict(parent_document_id=key, parent_run_id=name, source_id=sid,
                           duplicate_group=group, source_group_id=digest(["scidat-source-group-v1",group]),
                           origin=origin, label=label, lang=d["lang"], article_path=path,
                           article_sha256=sha, chars=len(text), bytes=len(data))
                parent, intervals = segment_document(release, doc, text, predict(text))
                ensure(key not in parents, "Parent collision")
                parents[key] = parent
                links.extend(intervals)
                pieces.extend(segment_record(v,text) for v in intervals)
            if pos % 25 == 0:
                print("boundary", name, pos, len(unique), len(pieces), flush=True)
    spec = dict(name=name, release=release, settings=cfg, implementation=filehash(Path(__file__)),
                parameters=params, runtime=runtime, input=identity, parents=parents, links=links,
                pieces_hash=digest(pieces), non_final=True)
    seal(folder/"plan.json", spec)
    print("prepared",name,len(parents),len(pieces),flush=True)
    return spec


def restore(root, name, pilot, folder):
    from pipeline.io import filehash, hexdigest, read, safe_parts
    from pipeline.segment_source import digest
    from pipeline.segments import parameters, segment_record
    directory, cfg, inputs, cohort, meta, identity = check_inputs(root, name, pilot)
    spec = read(folder/"plan.json")
    ensure(spec["name"] == name and spec["implementation"] == filehash(Path(__file__)) and
           spec["input"] == identity and spec["settings"] == cfg and spec["parameters"] == parameters(False,"cuda"),
           "Changed staging inputs")
    texts = {}
    for key, doc in spec["parents"].items():
        sid, origin = doc["source_id"], doc["origin"]
        body = directory.joinpath(*safe_parts(doc["article_path"])).read_bytes()
        ensure(hexdigest(body) == meta[sid, origin]["text_sha256"] == doc["article_sha256"], "Changed parent")
        texts[key] = body.decode("utf-8")
    ensure(len(texts) == len(meta), "Parent count")
    pieces, samples, join = [], [], {}
    for link in spec["links"]:
        pid = link["parent_document_id"]
        parent = spec["parents"][pid]
        item = segment_record(link, texts[pid])
        seg = item["segment_id"]
        ensure(hexdigest(item["text"].encode()) == link["sha256"] and seg not in join and
               len(item["text"]) == link["chars"] > 5000 and item["lang"] == parent["lang"], "Segment body")
        pieces.append(item)
        samples.append(dict(source_id=seg, origin=parent["origin"], text=item["text"], lang=item["lang"]))
        join[seg] = (parent["source_id"],link)
    ensure(digest(pieces)==spec["pieces_hash"], "Changed segments")
    return spec, inputs, pieces, samples, join


def check_release(spec, pieces, parents, official, links):
    ensure(spec["parents"] == parents, "Boundaries, parents or remainders differ")
    ensure(spec["links"] == links and pieces == official, "Segment release differs")


def recalculate(root, name, pilot, folder):
    from pipeline.analysis import validate
    from pipeline.io import canonical, filehash, read
    from measurement.engine import measure
    from .replication import seal
    from .priority_whole import PREFIX
    spec, inputs, pieces, samples, join = restore(root,name,pilot,folder)
    target = folder / "cache"
    previous = None
    if pilot:
        directory = root / "lab/exports/segments" / spec["release"]
        check_release(spec, pieces, *segment_records(directory))
        previous = root / "assessment" / name / "segments"
        print("pilot release confirmed",name,len(samples),flush=True)
    ensure(shutil.disk_usage(root).free > (60 << 30), "Disk reserve")
    last = -1e20

    def progress(stage, done=0, total=0, **kwargs):
        nonlocal last
        if time.monotonic() - last >= 35 or done == total:
            last = time.monotonic()
            print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), stage, done, total, flush=True)

    observations = measure(samples, target, spec["settings"], previous=previous, progress=progress)
    ensure(len(observations) == len(samples), "Lost segment")
    result = []
    for record, sample in zip(observations, samples, strict=True):
        seg = record["source_id"]
        sid, link = join[seg]
        sha = link["sha256"]
        ensure(seg == sample["source_id"] and record["origin"] == sample["origin"] and
               record["text_sha256"] == sha, "Observation mismatch")
        validate(record, dict(lang=inputs[sid]["lang"], source_sha256=sha, article_sha256=sha,
                              source_chars=link["chars"], generated_chars=link["chars"]))
        result.append(pack(record, sid, inputs[sid]["quintile"], link["ordinal"]))
    data = dict(stage="provisional", plan=filehash(folder / "plan.json"), segments=len(samples),
                method=filehash(target/"measurement-checkpoints/method.json"),
                counts=dict(Counter(r["lang"]+"/"+r["origin"] for r in samples)))
    if pilot:
        original = read(previous/"measurements.json")
        ensure(canonical(observations) == canonical(original),
               "Pilot replay differs from independently measured observations")
        data.update(reference=filehash(previous/"measurements.json"), stage="pilot_exact")
    else:
        path = root / PREFIX / "assessment" / name / "segments"
        data["observations"] = report(result, path, dict(data))["observations_sha256"]
    seal(folder/"ready.json",data)
    print("complete", data["stage"], name, len(samples), flush=True)


def finish(root, name, folder):
    from pipeline.io import filehash, read
    from .priority_whole import PREFIX
    from .replication import seal
    archive = root / "lab/exports" / (name+".zip")
    dest = root / "assessment" / name
    checkout = root / "code" / name
    settings, inputs = whole(archive, checkout, dest/"whole")
    checked = dict(used=False)

    def verify(parents, official, links, samples):
        if not (folder/"ready.json").is_file():
            checked["reason"] = "incomplete"
            return None
        try:
            spec, _, pieces, prior, _ = restore(root,name,False,folder)
            check_release(spec,pieces,parents,official,links)
            ready = read(folder/"ready.json")
            ensure(samples == prior and settings == spec["settings"] and
                   ready["plan"] == filehash(folder/"plan.json") and
                   ready["method"] == filehash(folder/"cache/measurement-checkpoints/method.json"),
                   "Unverified checkpoint input")
        except (ValueError, KeyError, OSError, TypeError) as err:
            print("recompute all independently", str(err)[:160], flush=True)
            checked["reason"] = str(err)[:160]
            return None
        checked.update(used=True, ready=filehash(folder/"ready.json"))
        return folder / "cache"

    parts(archive, checkout, root/"lab", dest/"segments", settings, inputs, validate_cache=verify)
    segments = dest/"segments"
    checked["actual"] = filehash(segments/"observations.jsonl")
    if checked["used"]:
        early = root / PREFIX / "assessment" / name / "segments"
        ensure(checked["actual"] == filehash(early/"observations.jsonl") ==
               read(folder/"ready.json")["observations"], "Official observations differ from precomputation")
    seal(folder/"verified.json",checked)
    print("verified release and full segment measurements",name,checked,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("name")
    parser.add_argument("mode",choices=("pilot","boundaries","compute","final"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    checkout = (root / "code" / args.name).resolve(strict=True)
    ensure(checkout.parent == root/"code", "Unexpected checkout")
    sys.path.insert(0,str(checkout))
    import run
    from pipeline.io import filehash, identifier, lock, read
    from .replication import PILOT, REFERENCE
    from .priority_whole import IDS
    from .shift_context import STUDY
    run.runtime_environment(False)
    name = identifier(args.name)
    pilot = args.mode == "pilot"
    ensure(name in ((REFERENCE,PILOT) if pilot else IDS), "Unexpected run")
    folder = root / AREA / name
    if args.mode=="final":
        with lock(root/"checks"/(name+"-assessment.lock")):
            finish(root,name,folder)
        return
    with lock(folder / ".lock"):
        if not pilot:
            for tag in (REFERENCE,PILOT):
                ensure(read(root/AREA/tag/"ready.json")["stage"]=="pilot_exact", "Missing calibration")
            ensure(read(root/STUDY/"combined.json")["preview"] == filehash(root/STUDY/"preview.json"),
                   "Unconfirmed measured panel")
        if pilot or args.mode == "boundaries":
            build(root,name,pilot,folder)
        if pilot or args.mode == "compute":
            recalculate(root,name,pilot,folder)


if __name__ == "__main__":
    main()
