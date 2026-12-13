"""Read-only, early evaluation of all three primary whole-text metrics.

The normal run and the archive checks remain independent and authoritative.
Use the same engine, transformation checkpoints and full-document aggregation.
No dependency on the progress of a document enters eligibility.
"""
import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

from .assessment import ensure, pack, report

IDS = ("iter002-control260-v1", "iter038-plain260-v1")
PANEL = "4c37f5b772af4f018f075b4873be1b5637f0fbdca7e9779b22b37a1be00b94ed"
STAGES = {"windows": ["kl_tts"], "shifts": ["delta_shift", "kl_shuffle"]}
PREFIX = "primary-whole-260-v1"
PLAIN = ("source_id", "origin", "lang", "text_sha256")


def material(root, name):
    from pipeline.io import canonical, filehash, hexdigest, read
    run = root / "lab" / "runs" / name / "result"
    cond = read(run / "conditions.json")
    manifest_path = run / "input/manifest.json"
    ensure(not cond["synthetic"] and filehash(manifest_path) == PANEL, "Unexpected input file")
    ensure(cond["dataset_manifest_sha256"] == hexdigest(canonical(read(manifest_path))),
           "Unexpected canonical input digest")
    cfg = cond["settings"]
    ensure(cfg["measurement"]["seed_policy"] == "document_origin_v1", "Legacy exclusions")
    for rel, checksum in cond["implementation"].items():
        ensure(filehash(root / "code" / name / rel) == checksum, "Checkout changed " + rel)
    method = read(run / "measurement-checkpoints" / "method.json")
    ensure(method["mode"] == "live" and method["settings"] == cfg["measurement"], "Live method")
    docs = read(run / "cohort.json")
    manifest = read(run / "input/manifest.json")["documents"]
    inputs = {x["source_id"]: x for x in manifest}
    ensure(len(docs) == len(manifest) == len(inputs) == 260, "Panel size")
    ensure({x["source_id"] for x in docs} == set(inputs), "Cohort membership")
    samples = []
    for doc in docs:
        sid = doc["source_id"]
        ensure(doc["source_sha256"] == inputs[sid]["sha256"], "Source identity")
        ensure(doc["lang"] == inputs[sid]["lang"], "Source language")
        ensure(doc["status"] in ("ok", "excluded"), "Unknown generation status")
        if doc["status"] != "ok":
            continue
        for side, field, count in (("human", "source", "source"), ("generated", "article", "generated")):
            data = (run / doc[field + "_path"]).read_bytes()
            ensure(hexdigest(data) == doc[field + "_sha256"], "Changed text")
            text = data.decode("utf-8")
            ensure(len(text) == doc[count + "_chars"], "Wrong length")
            samples.append(dict(source_id=sid, origin=side, lang=doc["lang"], text=text))
    paths = ("conditions.json", "cohort.json", "input/manifest.json", "measurement-checkpoints/method.json")
    return run, cfg, docs, inputs, samples, {p: filehash(run / p) for p in paths}


def inventory(root, out):
    from pipeline.io import filehash, read
    from measurement.engine import configuration, identity
    cases = [material(root, name) for name in IDS]
    first = cases[0]
    ensure(len(first[4]) == 520 and len(cases[1][4]) == 518, "Changed cohort")
    ensure(first[3] == cases[1][3], "Different inputs")
    for k in ("measurement", "transforms", "analysis"):
        ensure(first[1][k] == cases[1][1][k], "Different protocol " + k)
    ensure(first[-1]["measurement-checkpoints/method.json"] ==
           cases[1][-1]["measurement-checkpoints/method.json"], "Different live methods")
    settings = configuration(first[1])
    live = read(first[0] / "measurement-checkpoints/method.json")
    for k, v in identity(settings, False).items():
        ensure(v == live[k], "Runtime differs from main " + k)
    # H is measured once for both arms. Verify byte identity of the complete
    # documents and of the real operator draws on every shared human source.
    from transforms import prepare
    baseline = {}
    for idx, (run, cfg, _, _, samples, _) in enumerate(cases):
        def forbid(*args, **kwargs):
            if "source_id" in kwargs:
                raise ValueError("Missing or incompatible transformation checkpoint")
        changes = prepare(samples, out / IDS[idx] / "shifts", cfg, previous=run, progress=forbid)
        for sample in samples:
            if sample["origin"] != "human":
                continue
            sid = sample["source_id"]
            pair = (sample, changes[sid, "human"])
            if idx == 0:
                baseline[sid] = pair
            else:
                ensure(baseline[sid] == pair, "Human source or transformation differs")
        print(IDS[idx], "verified transformations", len(changes), flush=True)
    spec = dict(study=PREFIX, panel=PANEL, runs=dict(zip(IDS, [x[-1] for x in cases])),
                human="measure each shared source once, separately compare both ZIPs",
                program=filehash(Path(__file__)), stages=STAGES, profiles=["main"])
    freeze(out / "inputs.json", spec)
    return cases, spec


def freeze(path, value):
    from pipeline.io import read, save
    if path.exists():
        ensure(read(path) == value, "Registry mismatch " + str(path))
    else:
        save(path, value)


def key(r):
    return r["source_id"], r["origin"]


def measure_stage(cases, out, stage):
    from measurement.engine import measure
    from pipeline.io import canonical, filehash, hexdigest, read
    for idx, (run, cfg, _, _, data, _) in enumerate(cases):
        name = IDS[idx]
        dst = out / name / stage
        receipt = dst / "receipt.json"
        records = dst / "records.jsonl.gz"
        if receipt.is_file():
            ensure(filehash(records) == read(receipt)["records"], "Damaged early records")
            continue
        samples = [v for v in data if idx == 0 or v["origin"] != "human"]
        config = deepcopy(cfg)
        # Additional diagnostic profiles are absent from this pass only.
        # Engine component keys and input hashes are checked by the engine.
        config["measurement"]["shift_profiles"] = ["main"]
        stamp = [-1]

        def progress(phase, completed, n, **kwargs):
            ensure(not phase.startswith("transformations") or "source_id" not in kwargs, "Unexpected redraw")
            if phase in ("measurement.shifts", "measurement.topology") and (
                    completed % 10 == 0 or completed == n) and stamp[0] != completed:
                print(datetime.now(timezone.utc).isoformat(), name, stage, completed, n, flush=True)
                stamp[0] = completed

        rows = measure(samples, dst, config, progress=progress, previous=run, metrics=STAGES[stage])
        ensure(list(map(key, rows)) == list(map(key, samples)), "Stage order or count changed")
        method = read(dst / "measurement-checkpoints/method.json")
        signature = hexdigest(canonical(method))
        ensure(all(r["measurement_signature"] == signature for r in rows), "Stage method")
        for r, s in zip(rows, samples):
            ensure(r["text_sha256"] == hexdigest(s["text"].encode()), "Stage text")
        # Save exact window coordinates and means, with complete fits retained
        # separately in the untouched per-window engine checkpoints.
        for r in rows:
            if "windows" in r:
                r["windows"] = [{k: v for k, v in w.items() if k != "fit"} for w in r["windows"]]
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=dst, delete=False) as raw:
            tmp = Path(raw.name)
            with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=2, mtime=0) as writer:
                for r in rows:
                    writer.write(canonical(r) + b"\n")
        tmp.replace(records)
        freeze(receipt, dict(n=len(samples), method=signature, records=filehash(records)))
        print("saved", name, stage, len(rows), flush=True)


def retrieve(path):
    from pipeline.io import filehash, read
    info = read(path / "receipt.json")
    src = path / "records.jsonl.gz"
    ensure(filehash(src) == info["records"], "Corrupt stage")
    with gzip.open(src, "rt", encoding="utf-8") as f:
        rows = [json.loads(s) for s in f]
    ensure(len(rows) == info["n"] == len(set(map(key, rows))), "Observation count")
    ensure(all(r["measurement_signature"] == info["method"] for r in rows), "Stage signature")
    return {key(r): r for r in rows}, info


def combine(cases, out, spec):
    from pipeline.analysis import validate, balance, length_strata
    from pipeline.io import canonical, hexdigest, read
    inherited = {}
    for idx, (run, cfg, cohort, inputs, data, _) in enumerate(cases):
        name = IDS[idx]
        blocks = [retrieve(out / name / stage) for stage in STAGES]
        methods = [d[1]["method"] for d in blocks]
        signature = hexdigest(canonical(methods))
        meta = {r["source_id"]: r for r in cohort}
        strata, _ = length_strata(meta, read(run / "input/manifest.json"))
        packed = []
        bad = set()
        for s in data:
            sid, origin = key(s)
            if idx and origin == "human":
                row = inherited[sid]
            else:
                a, b = [v[0][key(s)] for v in blocks]
                ensure(all(a[f] == b[f] for f in PLAIN), "Different stage inputs")
                reasons = a["reasons"] + b["reasons"]
                row = {**a, **b, "phd": None, "mle": None, "measurement_signature": signature,
                       "reasons": reasons, "reason": "; ".join(reasons) or None,
                       "status": "invalid" if reasons else "ok"}
                if not idx and origin == "human":
                    inherited[sid] = row
            ensure(row["measurement_signature"] == signature, "Different primary methods")
            validate(row, meta[sid])
            if row["status"] == "invalid":
                bad.add(sid)
            packed.append(pack(row, sid, strata[sid]))
        memberships = [dict(meta[sid], quintile=strata[sid],
                            rank_sha256=hexdigest(("scidat.balance.v1:42:" + sid).encode())) for sid in sorted(meta)]
        for m in memberships:
            if m["source_id"] in bad:
                m.update(status="excluded", reason="invalid metric")
        balance(memberships)
        eligible = {x["source_id"] for x in memberships if x["status"] == "ok"}
        for r in packed:
            r["official"] = r["pair_id"] in eligible
        provenance = dict(preliminary=True, arm=name, inputs=spec, receipts=[v[1] for v in blocks],
                          excluded=[m["source_id"] for m in memberships if m["status"] != "ok"])
        print(name, "early whole-text check, exclusions", provenance["excluded"])
        report(packed, out / "assessment" / name / "whole", provenance)


def compare_archives(root, out):
    from pipeline.io import read, filehash
    fields = (*PLAIN, "tts", "shuffle", "perturbation", "pair_id", "quintile", "official", "status",
              "windows", "tokens")
    receipt = {}
    for name in IDS:
        items = []
        refs = []
        for path in (out, root):
            folder = path / "assessment" / name / "whole"
            src = folder / "observations.jsonl"
            ref = read(folder / "summary.json")
            ensure(filehash(src) == ref["observations_sha256"], "File mismatch")
            rows = [json.loads(s) for s in src.read_text("utf-8").splitlines()]
            items.append({key(r): r for r in rows})
            ensure(len(items[-1]) == len(rows), "Repeated observation")
            refs.append(ref["observations_sha256"])
        x, y = items
        ensure(set(x) == set(y), "Archive and preview inventories differ")
        diff = {k: sum(x[i][k] != y[i][k] for i in x) for k in fields}
        diff["main_profile"] = sum(x[i]["shift_profiles"]["main"] != y[i]["shift_profiles"]["main"] for i in x)
        print(name, len(x), diff)
        receipt[name] = dict(files=refs, differences=diff)
    freeze(out / "agreement.json", receipt)
    ensure(not any(n for r in receipt.values() for n in r["differences"].values()), "Early report invalidated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("inventory", *STAGES, "combine", "check"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    sys.path.insert(0, str(root / "code" / IDS[0]))
    import run
    from pipeline.io import lock
    run.runtime_environment(False)
    out = root / PREFIX
    with lock(out / (args.stage + ".lock")):
        if args.stage == "check":
            compare_archives(root, out)
            return
        cases, spec = inventory(root, out)
        if args.stage in STAGES:
            measure_stage(cases, out, args.stage)
        elif args.stage == "combine":
            combine(cases, out, spec)
        print("complete", args.stage, flush=True)


if __name__ == "__main__":
    main()
