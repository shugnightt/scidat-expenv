"""Verify every fit, reuse the same test draws across arms and report each initialization."""
import argparse
import math
import os
from pathlib import Path

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, lock, read
from .paired_panel import PRIMARY, ensure, external
from .expanded_panel import NAME, ARMS, panel
from .expanded_transfer import EXTRA, INTERNAL, checked, expected
from .replication import seal
from .paired_outcomes import base_schedule, check_logits, identity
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


CONTRASTS = (("mixed","brief"),("mixed","outline"),("brief","outline"))


def rates(labels,score,w):
    actual = w@labels
    human = w.sum(axis=1)-actual
    ensure((actual>0).all() and (human>0).all(),"Missing class")
    return dict(fpr=(w@((1-labels)*(score>=0)))/human,fnr=(w@(labels*(score<0)))/actual)


def effects(rows,seeds,metric):
    m = {key:np.stack([rows[key,s][metric] for s in seeds]) for key in ARMS}
    for a,b in CONTRASTS:
        m[a+"-"+b] = m[a]-m[b]
    return m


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
            logits = check_logits(info,labels,receipt["cut"])
            arr = measure(labels,logits,weights)
            arr.update(rates(labels,logits,weights))
            tn,fp,fn,tp = info["tn_fp_fn_tp"]
            ensure(arr["fpr"][0]==fp/(fp+tn) and arr["fnr"][0]==fn/(fn+tp),"Error rate mismatch")
            ensure(all(math.isclose(arr[k][0],info[k],abs_tol=1e-12,rel_tol=0) for k in OUTCOMES),
                   "Failed score check")
            rows[arm,seed] = arr
            points[folder.name] = {k:v for k,v in info.items() if k!="scores"}
        summaries = {}
        for metric in (*OUTCOMES,"fpr","fnr"):
            mat = effects(rows,seeds,metric)
            stats = {k:dict(by_seed=[describe(x) for x in values], mean=describe(values.mean(axis=0)))
                     for k,values in mat.items()}
            if how=="whole" and track in PRIMARY and metric in OUTCOMES:
                stats["mixed-brief"]["bonferroni_4"] = np.quantile(mat["mixed-brief"][:,1:].mean(axis=0),
                                                             [.00625,.99375]).tolist()
            summaries[metric] = stats
            if how=="whole":
                print(track,metric,"outline brief mixed and paired changes",*[round(v[:,0].mean(),5) for v in mat.values()],
                      "by seed",mat["mixed-brief"][:,0].round(5).tolist(),
                      "95%",np.round(stats["mixed-brief"]["mean"]["q"][::2],5).tolist(),flush=True)
        table["protocols"][how] = dict(metrics=summaries, checkpoints=points)
        output[how] = rows
    return table, output


def compare(root, mode):
    final = mode=="final"
    extended = mode!="primary"
    samples, config = panel(root,check=final)
    seeds = config["seeds"]
    fits = {(name,s):frozen(root,name,s,extended) for name in ARMS for s in seeds}
    standard = fits["outline",seeds[0]][1]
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
    ensure(all(result["tracks"][k]["schedule"]==result["tracks"][INTERNAL[0]]["schedule"] for k in INTERNAL),
           "Internal resampling differs between domains")
    seal(root/NAME/(mode+"-outcomes.json"),result)
    print("verified",mode,len(result["fits"]),"fits",len(result["tracks"]),"tests",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("primary","final"))
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base/"checks/transfer-comparison.lock"):
        compare(base,args.mode)
