"""Verify complete observations, measure only ordered deficits, and seal the native rosters."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback
from generation.records import digest
from measurement import engine
from measurement.geometry import windows
from pipeline.io import filehash, hexdigest, lock, read, save, canonical
from .final18_external import ROOT, OUT, HOME, SLUGS, V10_SIGNATURE, runtime, TARGET, token_count
from .assessment import ensure, statistics
from .independent_primary import scalar
from .night18_score import FIELDS
from .replication import seal

BATCH = 160
FULL = ("phd_human","phd_machine","mle","kl_tts","delta_shift","kl_shuffle")
THREE = ("kl_tts","delta_shift","kl_shuffle")
GPU = Path.home()/".scidat-replay16-gpu.lock"


def configuration():
    src=ROOT/"lab/runs/night18-b09-v1/result"
    method=read(src/"measurement-checkpoints/method.json")
    ensure(digest(method)==V10_SIGNATURE,"Unknown archived method")
    cfg=read(src/"conditions.json")["settings"]
    ensure(method["settings"]==engine.configuration(cfg)
           and method["transformations"]==cfg["transforms"] and method["metrics"]==sorted(FULL),
           "Wrong reference method")
    return cfg,method


def review_row(d,full=True):
    """Coverage and validity only. Do not select by numerical quality."""
    missing=[k for k in (("phd","mle") if full else ())+("tts","perturbation","shuffle")
             if d.get(k) is None or not math.isfinite(d[k])]
    t,w=d["token_coverage"],d["window_coverage"]
    count=t["n_tokens"]
    coords=windows(count,100,32)
    ensure(t["input_sha256"]==d["text_sha256"] and count==t["tokens_covered"]==w["n_tokens"]
           and t["truncated_tokens"]==0 and w["width"]==100 and w["stride"]==32
           and w["n_windows"]==len(coords) and w["covered"]==(count if coords else 0)
           and coords==[(v["start"],v["end"]) for v in d["windows"]],"Window coverage")
    if w["n_valid"]!=len(coords) or not coords:
        missing.append("windows")
    if full:
        ensure(d["fits"]["phd"]["n_points"]==count==d["fits"]["mle"]["n_points"]
               and [e["k"] for e in d["fits"]["mle"]["by_k"]]==[10,15,20],"Incomplete fits")
        if any(e["reason"] or e["value"] is None for e in d["fits"]["mle"]["by_k"]):
            missing.append("mle_k")
        if d["diagnostic_reasons"]:
            missing.append("diagnostic")
    main=d["shift_profiles"]["main"]
    ensure(all(main[k]==d[k] for k in ("shuffle","perturbation")) and
           main["e5_coverage"]["original"]["input_sha256"]==d["text_sha256"] and
           all(v["n_tokens"]==v["tokens_covered"] for v in main["e5_coverage"].values()),
           "E5 coverage")
    if d["status"]!="ok" and not missing:
        missing.append("incomplete")
    return dict(usable=not missing,missing=missing,source_id=d["source_id"],method=d["measurement_signature"],
                n_tokens=count, n_windows=len(coords), dose=d.get("perturbation_trace",{}),
                **{k:d.get(k) for k in ("phd","mle","tts","perturbation","shuffle")})


def sample(d):
    return {k:d[k] for k in ("source_id","origin","text","lang")}


def batch_run(path, docs, full=True):
    path.mkdir(exist_ok=True,parents=True)
    identity=[(r["source_id"],r["origin"],r["lang"],hexdigest(r["text"].encode())) for r in docs]
    ensure(all(v[-1]==r["text_sha256"] for v,r in zip(identity,docs)),"Observation text changed")
    target=path/"values.json"
    cfg,method=configuration()
    wanted=FULL if full else THREE
    method["metrics"]=sorted(wanted)
    expected=digest(method)
    seal(path/"request.json",dict(method=expected,ordered=[list(v) for v in identity]))
    if not target.is_file():
        last=0
        def progress(stage,i=0,total=0,**kw):
            nonlocal last
            if time.monotonic()-last>30:
                last=time.monotonic()
                save(path/"progress.json",dict(stage=stage,i=i,n=total,at=datetime.now(timezone.utc).isoformat()))
        with GPU.open("a") as gpu:
            print("waiting",path.parent.name,path.name,len(docs),flush=True)
            fcntl.flock(gpu.fileno(),fcntl.LOCK_EX)
            ensure(shutil.disk_usage(ROOT).free>13*1024**3,"Low disk")
            born=time.monotonic()
            print("measuring",path.parent.name,path.name,len(docs),flush=True)
            actual=engine.identity(engine.configuration(cfg),False)
            actual.update(metrics=sorted(wanted),transformations=cfg["transforms"])
            ensure(digest(actual)==expected,"Method mismatch "+str([k for k in actual if actual[k]!=method.get(k)]))
            values=engine.measure([sample(d) for d in docs],path,cfg,progress=progress,metrics=wanted)
            elapsed=time.monotonic()-born
        compact=[]
        for key,d in zip(identity,values,strict=True):
            ensure(key==(d["source_id"],d["origin"],d["lang"],d["text_sha256"])
                   and d["measurement_signature"]==expected,"Wrong measured identity")
            compact.append(review_row(d,full))
        save(target,dict(method=expected,values=compact,seconds=elapsed,identity=digest(identity),sha=digest(compact)))
        print("measured",path,len(docs),round(elapsed,1),"s",sum(v["usable"] for v in compact),flush=True)
    saved=read(target)
    ensure(saved["identity"]==digest(identity) and saved["method"]==expected
           and digest(saved["values"])==saved["sha"] and len(saved["values"])==len(identity),"Cache mismatch")
    return saved["values"]


def load(slug):
    area=OUT/slug
    plan=read(area/"plan.json")
    ensure(filehash(area/"pool.jsonl")==plan["pool"] and plan["protected"]==filehash(HOME/"protected-v1.json"),
           "External roster has changed")
    rows=[json.loads(line) for line in (area/"pool.jsonl").open(encoding="utf-8")]
    ensure(all(r["text_sha256"]==hexdigest(r["text"].encode()) for r in rows),"Input hash error")
    return plan,rows


def assemble(pool,cycle):
    groups=defaultdict(list)
    checks=[]
    if cycle:
        used=Counter()
        for h,g in zip(pool[::2],pool[1::2],strict=True):
            ensure(h["group"]==g["group"] and h["origin"]=="human" and g["origin"]=="generated","PAN group drift")
            model=g["generator"]
            if used[model]>=cycle[model]:
                continue
            if any(d["value"] and not d["value"]["usable"] for d in (h,g)):
                continue
            used[model]+=1
            if h["value"] and g["value"]:
                groups[("en","human")].append(h)
                groups[("en","generated")].append(g)
            else:
                checks.extend(d for d in (h,g) if not d["value"])
    else:
        pos=Counter()
        for d in pool:
            key=d["lang"],d["origin"]
            if pos[key]>=TARGET:
                continue
            if not d["value"]:
                checks.append(d)
            elif d["value"]["usable"]:
                groups[key].append(d)
            else:
                continue
            pos[key]+=1
    return groups,checks


def observations(selected):
    rows=[]
    for d in selected:
        v=d["value"]
        tokens=v.get("n_tokens")
        if tokens is None:
            # Legacy compact records omit the length diagnostic used only for scalar AUC.
            tokens=token_count(d["text"])
        ensure(tokens>=100,"No complete TTS window")
        rows.append(dict(source_id=d["source_id"],origin=d["origin"],lang=d["lang"],tokens=tokens,
                         **{k:v[k] for k in ("tts","perturbation","shuffle")}))
    return rows


def evaluate(selected):
    rows=observations(selected)
    primary=statistics(rows)
    check=scalar(rows)
    n=len(rows)//2
    ensure(n in (500,1000) and primary["n"]==primary["valid_delta"]==primary["valid_tts"]==
           primary["valid_shuffle"]==[primary["n_index"]]*2==[n,n]
           and len({d["norm"] for d in selected})==len(rows),"Incomplete/same-document external roster")
    ensure(all(abs(primary[k]-check[k])<1e-10 for k in FIELDS),"Independent numbers disagree")
    return primary


def track(slug,allow,one=False):
    area=OUT/slug
    plan,pool=load(slug)
    sequence=[]
    rounds=0
    full=slug!="coffeebank"
    while True:
        groups,checks=assemble(pool,plan["cycle"])
        if not checks:
            break
        part=checks[:BATCH if full else 48]
        target=area/"measurement"/f"part-{len(sequence):03d}"
        if not (target/"values.json").exists() and (not allow or (one and rounds)):
            print("pending",slug,len(checks),flush=True)
            break
        if not (target/"values.json").exists():
            rounds+=1
        data=batch_run(target,part,full)
        sequence.append(filehash(target/"values.json"))
        for d,v in zip(part,data,strict=True):
            ensure(d["source_id"]==v["source_id"] and not d["value"],"Wrong top-up")
            d["value"]=v
    langs=sorted(set(r["lang"] for r in pool))
    final,selected={},[]
    for lang in langs:
        subset=[d for side in ("human","generated") for d in groups[lang,side]]
        n=[len(groups[lang,c]) for c in ("human","generated")]
        if n!=[TARGET,TARGET]:
            print("open",slug,lang,n,flush=True)
            continue
        selected.extend(subset)
        label=area/(lang+"-complete.json")
        entry=dict(plan=filehash(area/"plan.json"),roster=[{k:v for k,v in d.items() if k!="text"} for d in subset])
        if not label.is_file():
            entry["metrics"]=evaluate(subset)
            seal(label,entry)
        old=read(label)
        ensure(old["plan"]==entry["plan"] and old["roster"]==entry["roster"],"Frozen membership mismatch")
        final[lang]=old["metrics"]
        print("sealed",slug,lang,dict(Counter((d["origin"],d["split"]) for d in subset)),
              [round(final[lang][k],6) for k in FIELDS],flush=True)
    if len(final)==2:
        label=area/"all-complete.json"
        if not label.is_file():
            seal(label,dict(metrics=evaluate(selected),roots=[filehash(area/(l+"-complete.json")) for l in langs]))
        print("bilingual",slug,[round(read(label)["metrics"][k],6) for k in FIELDS],flush=True)
    if not checks:
        seal(area/"execution.json",dict(rounds=sequence,complete=sorted(final),
             losses=[dict(id=d["source_id"],why=d["value"]["missing"]) for d in pool
                     if d["value"] and not d["value"]["usable"]]))


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slug",nargs="*",default=list(SLUGS))
    cli.add_argument("--measure",action="store_true")
    cli.add_argument("--one",action="store_true")
    args=cli.parse_args()
    runtime()
    failures=[]
    for slug in args.slug:
        try:
            ensure(slug in SLUGS and (OUT/slug/"plan.json").is_file(),"Unprepared track "+slug)
            with lock(OUT/slug/"driver.lock"):
                track(slug,args.measure,args.one)
        except Exception:
            print("failed",slug,flush=True)
            failures.append(slug)
            traceback.print_exc()
    print("errors",failures,flush=True)
    if failures:
        raise SystemExit(2)


if __name__=="__main__":
    main()
