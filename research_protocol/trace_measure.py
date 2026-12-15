"""Run the registered full-document measurements on three LLMTrace chain panels."""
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


def register(root, area):
    from pipeline.io import filehash, read
    from measurement.engine import configuration, identity, digest
    from .trace_chains import registry
    plan, texts = registry(root)
    path = root/"lab/runs"/IDS[0]/"result/conditions.json"
    baseline = read(path)
    ensure(baseline["run_id"]==IDS[0] and not baseline["synthetic"],"Wrong release")
    for key, sha in baseline["implementation"].items():
        ensure(filehash(root/"code"/IDS[0]/key)==sha,"Changed implementation")
    config = baseline["settings"]
    config["measurement"]["shift_profiles"] = ["main"]
    expected = {}
    for kind, requested in STAGES.items():
        proto = identity(configuration(config), False, standard_e5=False)
        proto.update(metrics=sorted(requested),transformations=config["transforms"])
        expected[kind] = digest(proto)
        for arm in IDS:
            stored = read(root/PREFIX/arm/kind/"receipt.json")
            ensure(stored["method"]==expected[kind],"Primary method mismatch")
    plan.update(config=config, stages=expected, implementation=filehash(Path(__file__)),
                baseline=filehash(path))
    freeze(area/"plan.json",plan)
    return plan,texts


def check(row, meta, kind, expected):
    ensure(row["source_id"]==meta["key"] and row["measurement_signature"]==expected and
           all(meta[k]==row[k] for k in ("origin","lang","text_sha256")), "Row identity")
    if kind=="windows":
        t,w = row["token_coverage"],row["window_coverage"]
        n = t["n_tokens"]
        want = 0 if n<100 else 1+(n-100+31)//32
        ensure(t["input_sha256"]==meta["text_sha256"] and n==t["tokens_covered"]==w["n_tokens"]
               and w["width"]==100 and w["stride"]==32 and w["n_windows"]==want
               and w["covered"]==(n if want else 0)
               and (row["tts"] is not None)==(want>0 and w["n_valid"]==want),"Window coverage")
    else:
        c = row["e5_coverage"]
        ensure(c["original"]["input_sha256"]==meta["text_sha256"] and
               all(t["n_tokens"]==t["tokens_covered"]>0 for t in c.values())
               and set(row["shift_profiles"])=={"main"},"E5 coverage")
        ensure(all(row[k]==row["shift_profiles"]["main"][k] for k in ("perturbation","shuffle")),
               "Wrong profile")


def chunks(plan, panel, kind):
    items = [r for t in plan["panels"][panel]["roster"] for r in t["parts"]]
    size = 96 if kind=="windows" else 288
    for pos in range(0,len(items),size):
        yield f"part-{pos:04d}.json",items[pos:pos+size]


def measure_panel(root,area,plan,texts,panel,kind):
    from pipeline.io import read, filehash, hexdigest
    from measurement.engine import measure, digest
    folder = area/panel/kind
    target = folder/"machine"
    fields = ("source_id","origin","text_sha256","lang","measurement_signature","reasons")
    extra = (("tts","token_coverage","window_coverage") if kind=="windows" else
             ("shuffle","perturbation","e5_coverage","shift_profiles","zero_kind","transformation_signature",
              "perturbation_trace"))
    expected = plan["stages"][kind]
    checks = {}
    t0 = time.monotonic()
    for part,items in chunks(plan,panel,kind):
        dest = folder/part
        docs = []
        for r in items:
            text = texts[r["key"]]
            ensure(hexdigest(text.encode())==r["text_sha256"],"Changed source")
            docs.append(dict(source_id=r["key"],origin=r["origin"],lang=r["lang"],text=text))
        if not dest.is_file():
            ensure(shutil.disk_usage(root).free>(42<<30),"Disk reserve")

            def progress(stage, done=0, total=0, **kwargs):
                if done==total:
                    print(panel,kind,part,stage,done,round(time.monotonic()-t0),flush=True)

            measured = measure(docs,target,plan["config"],progress=progress,metrics=STAGES[kind])
            ensure(digest(read(target/"measurement-checkpoints/method.json"))==expected,"Method mismatch")
            packed = [{k:r[k] for k in (*fields,*extra)} for r in measured]
            for row,meta in zip(packed,items,strict=True):
                check(row,meta,kind,expected)
            freeze(dest,packed)
            del measured
            gc.collect()
        rows = read(dest)
        for row,meta in zip(rows,items,strict=True):
            check(row,meta,kind,expected)
        checks[part] = filehash(dest)
        print("checked",panel,kind,part,len(rows),flush=True)
    freeze(folder/"receipt.json",dict(parts=checks,plan=filehash(area/"plan.json")))


def collect(area,plan,panel,kind):
    from pipeline.io import filehash, read
    folder = area/panel/kind
    proof = read(folder/"receipt.json")
    ensure(proof["plan"]==filehash(area/"plan.json"),"Changed chain roster")
    records = []
    for part,items in chunks(plan,panel,kind):
        ensure(proof["parts"][part]==filehash(folder/part),"Altered observations")
        for r,meta in zip(read(folder/part),items,strict=True):
            check(r,meta,kind,plan["stages"][kind])
            records.append(r)
    ensure(len(records)==3*len(plan["panels"][panel]["roster"]),"Missing observations")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("plan",*STAGES))
    parser.add_argument("--panel")
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    checkout = (root/"code"/IDS[0]).resolve(strict=True)
    ensure(checkout.parent==(root/"code").resolve(),"Wrong checkout")
    sys.path.insert(0,str(checkout))
    os.chdir(checkout)
    import run
    from pipeline.io import lock
    from .trace_chains import STUDY
    run.runtime_environment(False)
    os.umask(0o077)
    area = root/"assessment"/STUDY
    with lock(area/".lock"):
        plan,texts = register(root,area)
    ensure(opt.panel is None or opt.panel in plan["panels"],"Unknown panel")
    for name,p in plan["panels"].items():
        if opt.panel and name!=opt.panel:
            continue
        print(name,p["counts"],Counter(t["parts"][1]["scenario"] for t in p["roster"]),
              "same generator",sum(t["model_same"] for t in p["roster"]),
              "human also present",sum(t["human_also_present"] for t in p["roster"]),flush=True)
        if opt.mode in STAGES:
            with lock(area/name/opt.mode/".lock"):
                measure_panel(root,area,plan,texts,name,opt.mode)


if __name__=="__main__":
    main()
