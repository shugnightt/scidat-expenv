"""Test the three primary measurements, unchanged, on both existing scientific tests.

This is a separate, same-domain diagnostic. It never writes into an official run,
changes the reference registry, matches documents on an outcome or trains a model.
"""
import argparse
from collections import Counter
import gc
import os
from pathlib import Path
import shutil
import sys
import time

from .assessment import ensure
from .priority_whole import PREFIX, IDS, STAGES, freeze

STUDY = "science-measures-v1"
TRIAL = "replicate-control-260-v1"
N = 143
MODES = ("plan", "shifts", "windows", "report", "verify")


def register(root, area):
    from pipeline.io import canonical, filehash, hexdigest, read
    from .science_panel import ID, panel
    from measurement.engine import configuration, identity, digest
    pre = root / PREFIX
    name = IDS[0]
    cond = read(root / "lab/runs" / name / "result/conditions.json")
    ensure(cond["run_id"] == name and not cond["synthetic"], "Parent")
    for key, sha in cond["implementation"].items():
        ensure(filehash(root / "code" / name / key) == sha, "Changed engine implementation")
    config = cond["settings"]
    config["measurement"]["shift_profiles"] = ["main"]
    expected = {}
    for kind, requested in STAGES.items():
        proto = identity(configuration(config), False, standard_e5=False)
        proto.update(metrics=sorted(requested), transformations=config["transforms"])
        expected[kind] = digest(proto)
        for arm in IDS:
            stored = read(pre / arm / kind / "receipt.json")
            ensure(stored["method"] == expected[kind], "Not the same primary method")
    tests = panel(root)
    samples = {}
    for lang in ("en", "ru"):
        items = []
        for example in tests[lang]:
            key = hexdigest(canonical([STUDY, lang, example["source_id"]]))
            ensure(hexdigest(example["text"].encode()) == example["sha"] and lang == example["lang"],
                   "Changed source")
            items.append(dict(key=key, source_id=example["source_id"], origin=("human", "generated")[example["label"]],
                              group=example["group"], lang=lang, text_sha256=example["sha"]))
        ensure(Counter(i["origin"] for i in items) == {"human": N, "generated": N} and
               len({i["key"] for i in items}) == N*2 and
               len({i["group"] for i in items}) == (N if lang == "en" else 2*N), "Science panel membership")
        samples[lang] = items
    plan = dict(panel=filehash(root / ID / "panel.json"), implementation=filehash(Path(__file__)),
                stages=expected, samples=samples, config=config, study=STUDY)
    freeze(area / "plan.json", plan)
    return plan, tests


def batches(plan, tests, lang, kind):
    items = plan["samples"][lang]
    docs = tests[lang]
    # The complete text is the indivisible unit. Limit simultaneous in-memory
    # window fit records. Neither segmentation nor inference batch size changes.
    step = (22 if lang == "ru" else 72) if kind == "windows" else 143
    for pos in range(0, len(items), step):
        samples = []
        for d, meta in zip(docs[pos:pos+step], items[pos:pos+step], strict=True):
            ensure(meta["source_id"] == d["source_id"] and meta["text_sha256"] == d["sha"], "Reordering")
            samples.append(dict(source_id=meta["key"], lang=lang, origin=meta["origin"], text=d["text"]))
        yield pos, samples


def check_row(row, meta, kind):
    ensure((row["source_id"], row["origin"], row["lang"], row["text_sha256"]) ==
           (meta["key"], meta["origin"], meta["lang"], meta["text_sha256"]), "Row identity")
    if kind == "windows":
        t, w = row["token_coverage"], row["window_coverage"]
        n = t["n_tokens"]
        ensure(t["input_sha256"] == meta["text_sha256"] and n == t["tokens_covered"] == w["covered"]
               and n >= 100 and w["width"] == 100 and w["stride"] == 32 and
               w["n_windows"] == 1 + (n-100+31)//32, "Partial document")
    else:
        cov = row["e5_coverage"]
        ensure(cov["original"]["input_sha256"] == meta["text_sha256"] and
               all(t["n_tokens"] == t["tokens_covered"] > 0 for t in cov.values()), "Partial E5")
        ensure(set(row["shift_profiles"]) == {"main"}, "Unexpected method")


def measure_panel(root, area, plan, tests, lang, kind):
    from pipeline.io import filehash, read
    from measurement.engine import measure, digest
    folder = area / lang / kind
    target = folder / "machine"
    checks = {}
    t0 = time.monotonic()
    fields = ("source_id","origin","text_sha256","lang","measurement_signature","reasons")
    extra = (("tts","token_coverage","window_coverage") if kind=="windows" else
             ("shuffle","perturbation","e5_coverage","shift_profiles","zero_kind","transformation_signature"))
    for pos, docs in batches(plan, tests, lang, kind):
        output = folder / f"part-{pos:04d}.json"
        if not output.is_file():
            ensure(shutil.disk_usage(root).free > (62 << 30), "Disk reserve")
            def progress(stage, done=0, total=0, **kwargs):
                if done == total:
                    print(lang, kind, pos, stage, done, "elapsed", round(time.monotonic()-t0), flush=True)
            data = measure(docs, target, plan["config"], progress=progress, metrics=STAGES[kind])
            ensure(len(data) == len(docs) and digest(read(target/"measurement-checkpoints/method.json")) ==
                   plan["stages"][kind], "Method mismatch")
            packed = [{k: r[k] for k in (*fields,*extra)} for r in data]
            del data
            gc.collect()
            freeze(output, packed)
        rows = read(output)
        ensure(len(rows) == len(docs), "Missing observation")
        for idx,r in enumerate(rows):
            check_row(r, plan["samples"][lang][pos+idx], kind)
            ensure(r["measurement_signature"] == plan["stages"][kind], "Stage signature")
        checks[output.name] = filehash(output)
        print(lang, kind, "verified", pos + len(rows), 2*N, flush=True)
    freeze(folder / "receipt.json", dict(parts=checks, plan=filehash(area/"plan.json")))


def collect(area, plan, tests, lang, kind):
    from pipeline.io import filehash, read
    folder = area / lang / kind
    info = read(folder / "receipt.json")
    ensure(info["plan"] == filehash(area/"plan.json"), "Changed registration")
    seen = []
    for pos, docs in batches(plan, tests, lang, kind):
        output = folder / f"part-{pos:04d}.json"
        ensure(info["parts"][output.name] == filehash(output), "Changed observations")
        rows = read(output)
        ensure(len(rows) == len(docs) and pos == len(seen), "Missing batch")
        for idx,r in enumerate(rows):
            check_row(r, plan["samples"][lang][pos+idx], kind)
            ensure(r["measurement_signature"] == plan["stages"][kind], "Signature drift")
        seen.extend(rows)
    ensure(len(seen) == 2*N, "Lost document")
    return seen


def resample(rows, lang):
    import numpy as np
    from measurement.bootstrap import REPEATS
    rng = np.random.default_rng(202612134)
    weights = np.zeros((REPEATS, len(rows)), np.int32)
    groups = sorted({r["group"] for r in rows})
    for side in ("human","generated"):
        indices = {r["group"]:i for i,r in enumerate(rows) if r["origin"] == side}
        keys = [g for g in groups if g in indices]
        ensure(len(keys) == N, "Group collision")
        if lang == "ru" or side == "human":
            picks = rng.integers(0,N,size=(REPEATS,N))
        else:
            ensure(keys == previous, "FARS pairing changed")
        np.add.at(weights, (np.arange(REPEATS)[:,None], np.asarray([indices[k] for k in keys])[picks]), 1)
        previous = keys
    ensure((weights.sum(axis=1) == N*2).all(), "Bootstrap mass")
    return weights


def summarize(root, area, plan, tests, lang):
    import numpy as np
    from pipeline.io import filehash, read
    from .uncertainty import compute, bands, difference
    from .independent_primary import scalar
    from .assessment import statistics
    from .compare_registry import same
    a = collect(area, plan, tests, lang, "windows")
    b = collect(area, plan, tests, lang, "shifts")
    rows = []
    for first, second, spec in zip(a,b,plan["samples"][lang], strict=True):
        t = first["token_coverage"]
        rows.append(dict(source_id=spec["key"], group=spec["group"], lang=lang, origin=spec["origin"],
                         tts=first["tts"], tokens=t["n_tokens"], shuffle=second["shuffle"],
                         perturbation=second["perturbation"], reasons=first["reasons"]+second["reasons"]))
    main = statistics(rows)
    obs = dict(counts=dict(Counter(reason for r in rows for reason in r["reasons"])),
               coverage=sum(r["tokens"] for r in rows), point=main,
               plan=filehash(area/"plan.json"),
               sources={k:filehash(area/lang/k/"receipt.json") for k in STAGES})
    print(lang, "primary", main["n"], main["valid_tts"], main["valid_delta"], main["valid_shuffle"],
          *[main[k] for k in ("kl_tts","delta","kl_shuffle","wasserstein")], flush=True)
    if not obs["counts"]:
        check = scalar(rows)
        ensure(same(check,main), "Independent arithmetic")
        obs["crosscheck"] = check
    freeze(area / lang / "point.json", obs)
    path = root / PREFIX / "assessment/uncertainty" / TRIAL / "whole" / lang.upper()
    spec = read(path / "summary.json")
    ensure(sha_match(path, spec), "Changed comparison panel")
    before, scores = compute(rows, resample(rows, lang))
    ensure(same(before,main), "Point drift")
    result = dict(primary=filehash(area/lang/"point.json"), panel=filehash(path/"summary.json"),
                  bands={k:bands(v) for k,v in scores.items()},changes={})
    with np.load(path / "draws.npz", allow_pickle=False) as mat:
        for i,name in enumerate(spec["names"]):
            refs = {k: mat[f"{i}_{k}"] for k in scores}
            info = difference(scores,refs)
            result["changes"][name] = info
            print(lang,name,"lower at SciDat",info["improves"],info["joint"],info["defined"],flush=True)
    freeze(area / lang / "contrasts.json", result)


def sha_match(path, data):
    from pipeline.io import filehash
    return (len(data["parents"]) == 128 and data["names"] == list(IDS) and
            data["draws_sha256"] == filehash(path / "draws.npz"))


def verify(root, area, lang):
    from pipeline.io import filehash, read
    reference = read(root / PREFIX / "agreement.json")
    ensure(set(reference) == set(IDS) and
           not any(n for a in reference.values() for n in a["differences"].values()), "Early data differ")
    formal = root / "assessment/uncertainty" / TRIAL / "whole" / lang.upper()
    spec = read(formal / "summary.json")
    ensure(sha_match(formal, spec), "Unverified comparison")
    path = root / PREFIX / "assessment/uncertainty" / TRIAL / "whole" / lang.upper()
    old = read(path / "summary.json")
    result = read(area/lang/"contrasts.json")
    ensure(result["panel"] == filehash(path/"summary.json") and sha_match(path, old) and
           old["parents"] == spec["parents"] and old["counts_sha256"] == spec["counts_sha256"] and
           result["primary"] == filehash(area/lang/"point.json"), "Different parents or counts")
    import numpy as np
    with np.load(path/"draws.npz",allow_pickle=False) as a, np.load(formal/"draws.npz",allow_pickle=False) as b:
        ensure(set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files),
               "Different replicate estimates")
    freeze(area/lang/"verified.json", dict(comparison=filehash(formal/"summary.json"),
                                          report=filehash(area/lang/"contrasts.json")))
    print("verified",lang,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=MODES)
    parser.add_argument("lang",choices=("ru","en"),nargs="?")
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    checkout = (root / "code" / IDS[0]).resolve(strict=True)
    ensure(checkout.parent == (root/"code").resolve(), "Invalid checkout")
    sys.path.insert(0,str(checkout))
    os.chdir(checkout)
    import run
    from pipeline.io import lock
    run.runtime_environment(False)
    os.umask(0o077)
    area = root / "assessment" / STUDY
    with lock(area / ".lock"):
        plan, tests = register(root, area)
        if opt.mode == "plan":
            print("verified diagnostic plan", STUDY, plan["stages"], flush=True)
            return
        ensure(opt.lang, "Specify one language")
        if opt.mode in STAGES:
            measure_panel(root,area,plan,tests,opt.lang,opt.mode)
        elif opt.mode == "report":
            summarize(root,area,plan,tests,opt.lang)
        else:
            verify(root,area,opt.lang)


if __name__ == "__main__":
    main()
