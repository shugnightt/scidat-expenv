"""Verify every fit, reuse the same test draws across arms and report each initialization."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, lock, read
from .paired_panel import ARMS, PRIMARY, ensure, external
from .measured_panel import NAME, panel
from .paired_transfer import EXTRA, INTERNAL, checked, expected
from .replication import seal
from .transfer_stats import REPETITIONS, OUTCOMES, describe, schedule, measure


def frozen(root, arm, seed, include_extra):
    name = arm+"-"+str(seed)
    folder = root/NAME/name
    fit = checked(folder, "fit.json", expected(False))
    receipts = {"fit":filehash(folder/"fit.json")}
    if include_extra:
        extra = checked(folder,"extra.json",expected(True))
        ensure(extra["trial"]==name and extra["best"]==fit["best"] and extra["cut"]==fit["cut"],
               "Mismatched extension")
        receipts["extra"] = filehash(folder/"extra.json")
    plan = read(folder/"plan.json")
    curve = read(folder/"learning-curve.json")
    ensure(fit["trial"]==name and plan["arm"]==arm and plan["seed"]==seed and
           plan["registration"]==filehash(root/NAME/"split.json") and
           plan["settings"]["updates"]==5*math.ceil(len(plan["train"])/4) and
           [c["successful_updates"] for c in curve]==[math.ceil(len(plan["train"])/4)*i for i in range(1,6)]
           and fit["best"]==max(curve,key=lambda c:c["validation_auc_first"]), "Invalid fit or checkpoint")
    ensure(all(filehash(Path(__file__).with_name(k+".py"))==v for k,v in plan["implementation"].items()),
           "Use matching training code")
    return folder,plan,dict(receipts=receipts,best=fit["best"],cut=fit["cut"])


def identity(rows):
    return [{k:r[k] for k in ("source_id","group","lang","sha","label")} for r in rows]


def base_schedule(rows, y):
    """Reuse the same parent draw in the two internal domains, including across both arms."""
    groups = defaultdict(lambda:defaultdict(list))
    for j,r in enumerate(rows):
        groups[r["lang"],r["quintile"]][r["group"]].append(j)
    rng = np.random.default_rng(2026121382)
    w = np.ones((REPETITIONS+1,len(y)),dtype=np.int16)
    strata = {}
    for key in sorted(groups):
        block = groups[key]
        n = len(block)
        strata[str(key)] = n
        a = rng.multinomial(n,np.full(n,1/n),size=REPETITIONS)
        for pos,g in enumerate(sorted(block)):
            indices = block[g]
            ensure(len(indices)==2 and sum(y[indices])==1, "Broken internal group")
            w[1:,indices] = a[:,pos,None]
    ensure(np.all(w@y==y.sum()) and np.all(w.sum(1)==len(y)), "Internal draws changed class ratio")
    return w,dict(groups=len(y)//2, strata=strata, weights_sha256=hexdigest(w.astype("<i2").tobytes()))


def check_logits(info, labels, cut):
    score = np.asarray(info["scores"])
    ensure(score.shape==labels.shape and np.isfinite(score).all() and info["validation_macro_cut"]==cut,
           "Invalid score or threshold")
    cm = np.bincount(2*labels+(score>=0),minlength=4)
    ensure(cm.tolist()==info["tn_fp_fn_tp"],"Confusion matrix check")
    return score


def scores(track, fits, docs, seeds):
    internal = track in INTERNAL
    labels = np.asarray([d["label"] for d in docs],dtype=np.int32)
    weights,spec = base_schedule(docs,labels) if internal else schedule(docs,labels,track)
    table = dict(test=hexdigest(canonical(identity(docs))), schedule=spec, protocols={})
    output = {}
    for how in ("whole","first"):
        rows,points = {},{}
        for (arm,seed),(folder,plan,receipt) in fits.items():
            src = read(folder/(track+".json"))
            ensure(identity(src["records"])==identity(docs),"Unmatched test "+track)
            if internal:
                ensure(src["records"]==plan["internal"][track],"Internal role mismatch")
            info = src["predictions"][how]
            arr = measure(labels,check_logits(info,labels,receipt["cut"]),weights)
            ensure(all(math.isclose(arr[k][0],info[k],abs_tol=1e-12,rel_tol=0) for k in OUTCOMES),
                   "Failed score check")
            rows[arm,seed] = arr
            points[folder.name] = {k:v for k,v in info.items() if k!="scores"}
        summaries = {}
        for metric in OUTCOMES:
            mat = {name:np.stack([rows[name,s][metric] for s in seeds]) for name in ARMS}
            mat["v38-v2"] = mat["v38"]-mat["v2"]
            stats = {k:dict(by_seed=[describe(x) for x in values], mean=describe(values.mean(axis=0)))
                     for k,values in mat.items()}
            if how=="whole" and track in PRIMARY:
                stats["v38-v2"]["bonferroni_4"] = np.quantile(mat["v38-v2"][:,1:].mean(axis=0),
                                                             [.00625,.99375]).tolist()
            summaries[metric] = stats
            if how=="whole":
                print(track,metric,"v2, v38, paired change",*[round(v[:,0].mean(),5) for v in mat.values()],
                      "by seed",mat["v38-v2"][:,0].round(5).tolist(),
                      "95%",np.round(stats["v38-v2"]["mean"]["q"][::2],5).tolist(),flush=True)
        table["protocols"][how] = dict(metrics=summaries, checkpoints=points)
        output[how] = rows
    return table, output


def compare(root, mode):
    final = mode=="final"
    extended = mode!="primary"
    samples, config = panel(root,check_archives=final)
    seeds = config["seeds"]
    fits = {(name,s):frozen(root,name,s,extended) for name in ARMS for s in seeds}
    standard = fits["v2",seeds[0]][1]
    result = dict(seeds=seeds,mode=mode,split=filehash(root/NAME/"split.json"), fits={},tracks={},
                  repeats=REPETITIONS, code=filehash(Path(__file__)))
    for (arm,seed),(folder,plan,meta) in fits.items():
        ensure(plan["settings"]==standard["settings"] and plan["implementation"]==standard["implementation"],
               "Unequal training settings")
        for role in ("train","validation"):
            ensure(identity(plan[role])==identity(samples[arm][role]) and
                   [r["source_id"] for r in plan[role]]==[r["source_id"] for r in standard[role]] and
                   [r["label"] for r in plan[role]]==[r["label"] for r in standard[role]], "Training order")
        values = read(folder/"validation.json")
        ensure(values["records"]==plan["validation"], "Validation changed")
        y = np.asarray([row["label"] for row in values["records"]],dtype=np.int32)
        for how,info in values["predictions"].items():
            check_logits(info,y,meta["cut"])
        result["fits"][folder.name] = dict(meta,validation={fmt:{k:v for k,v in item.items() if k!="scores"}
                                          for fmt,item in values["predictions"].items()})
    internal = {}
    for track in (*INTERNAL,*PRIMARY,*(EXTRA if extended else ())):
        if track in INTERNAL:
            docs = samples[track.split("-")[1]]["internal_test"]
        else:
            docs = external(root,track,config["external"][track])
        table,rows = scores(track,fits,docs,seeds)
        result["tracks"][track] = table
        if track in INTERNAL:
            internal[track] = rows
    ensure(result["tracks"]["internal-v2"]["schedule"]==result["tracks"]["internal-v38"]["schedule"],
           "Internal resampling differs between domains")
    result["same_model_target_change"] = {}
    for arm in ARMS:
        pairs = {}
        for k in OUTCOMES:
            values = np.stack([internal["internal-v38"]["whole"][arm,s][k]-
                               internal["internal-v2"]["whole"][arm,s][k] for s in seeds])
            pairs[k] = dict(by_seed=[describe(a) for a in values], mean=describe(values.mean(axis=0)))
        result["same_model_target_change"][arm] = pairs
    if final:
        result["archive_check"] = filehash(root/NAME/"archive-check.json")
    seal(root/NAME/("outcomes-"+mode+".json"), result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("primary","extended","final"))
    opt = parser.parse_args()
    base = opt.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base/"checks/transfer-comparison.lock"):
        compare(base,opt.mode)
