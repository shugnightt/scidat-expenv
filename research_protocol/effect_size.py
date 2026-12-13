"""Interpret the official aggregates on unchanged units: scalar rankings and offsetting shifts."""
import argparse
import math
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import draws_for
from pipeline.io import filehash, hexdigest, identifier, lock, read, safe_parts
from .assessment import ensure, segment_records, statistics
from .replication import seal
from .transfer_stats import measure, describe
from .uncertainty import load, population

FACTORS = ("chars", "tokens", "tts", "perturbation", "shuffle")


def lengths(root, name, fmt, rows):
    sources = {}
    if fmt == "whole":
        base = root/"lab/runs"/identifier(name)/"result"
        for d in read(base/"cohort.json"):
            if d["status"]!="ok":
                continue
            for key,origin in (("source","human"),("article","generated")):
                content=base.joinpath(*safe_parts(d[key+"_path"])).read_bytes()
                sources[d["source_id"],origin]=(hexdigest(content),len(content.decode()))
    else:
        folder=root/"lab/exports/segments"/(identifier(name)+"-gt5000-sat-v1")
        _,texts,_=segment_records(folder)
        for t in texts:
            k=t["segment_id"]
            ensure(k not in sources,"Duplicate segment")
            sources[k]=(hexdigest(t["text"].encode()),len(t["text"]))
    for r in rows:
        key=r["source_id"] if fmt=="segments" else (r["source_id"],r["origin"])
        sha,n=sources[key]
        ensure(sha==r["text_sha256"] and n>0,"Text identity")
        r["chars"]=n


def components(rows, labels, weights, delta):
    """Class means use the original class-specific denominators, including for segments."""
    values=np.asarray([r["perturbation"] for r in rows],dtype=float)
    ensure(np.isfinite(values).all() and (values>=0).all(),"Lexical coverage")
    groupings=[["all"]*len(rows), [r["lang"] for r in rows],
               [r["lang"]+"-"+str(r["quintile"]) for r in rows]]
    names=("total","by_language","by_cell")
    den=[weights@(labels==side).astype(float) for side in (0,1)]
    parts, rowspec = {}, {}
    for mode,cells in zip(names,groupings,strict=True):
        matrix=[]
        for cell in sorted(set(cells)):
            keep=np.asarray([s==cell for s in cells])
            sums=[weights@(values*(keep&(labels==side)))/den[side] for side in (0,1)]
            if mode=="total":
                divisor=sums[0]+sums[1]
                ensure((divisor>0).all() and math.isclose(math.log(sums[0][0]/sums[1][0]),delta,
                                                        abs_tol=1e-12),"Official mean mismatch")
            signed=200*(sums[0]-sums[1])/divisor
            matrix.append(abs(signed))
            rowspec[cell]=dict(contribution=describe(signed),counts=[int((keep&(labels==i)).sum()) for i in (0,1)])
        parts[mode]=np.sum(matrix,axis=0)
    ensure(np.all(parts["total"]<=parts["by_language"]+1e-9) and
           np.all(parts["by_language"]<=parts["by_cell"]+1e-9) and
           math.isclose(parts["total"][0],200*abs(math.tanh(delta/2)),abs_tol=1e-10),"Grouping invariant")
    return parts,rowspec


def item(root,name,fmt,spec,counts):
    data,meta=load(root/"assessment"/identifier(name)/fmt)
    arm=spec["arms"][name]
    ensure(meta["observations_sha256"]==arm["input_sha256"],"Observations changed")
    index={sid:i for i,sid in enumerate(spec["parents"])}
    rows=[r for r in data if r["pair_id"] in index]
    lengths(root,name,fmt,rows)
    point=statistics(rows)
    for k in ("delta","kl_tts","kl_shuffle","wasserstein"):
        ensure(math.isclose(point[k],arm["point"][k],abs_tol=1e-12,rel_tol=0),"Point drift "+k)
    labels=np.asarray([int(r["origin"]=="generated") for r in rows],dtype=np.int32)
    weights=counts[:,[index[r["pair_id"]] for r in rows]]
    ensure(np.all(weights@labels>0) and np.all(weights@(1-labels)>0),"Missing class in a draw")
    effects,contributions=components(rows,labels,weights,point["delta"])
    out=dict(n=point["n"],lexical={k:describe(v) for k,v in effects.items()},contributions=contributions,
             ranks={},inputs=meta["observations_sha256"])
    for k in FACTORS:
        x=np.asarray([r[k] for r in rows],dtype=float)
        ensure(np.isfinite(x).all(),"Unavailable scalar "+k)
        ranking=measure(labels,x,weights)["auroc"]
        effects["distance_"+k]=abs(ranking-.5)
        out["ranks"][k]=dict(auc=describe(ranking),distance=describe(effects["distance_"+k]),
                            medians=[float(np.median(x[labels==c])) for c in (0,1)])
    return out,effects


def analyze(root,study,fmt,scope):
    folder=root/"assessment/uncertainty"/identifier(study)/fmt/scope
    spec=read(folder/"summary.json")
    ensure(spec["scope"]==scope and spec["fmt"]==fmt and filehash(folder/"draws.npz")==spec["draws_sha256"],
           "Wrong study")
    with np.load(folder/"draws.npz",allow_pickle=False) as archive:
        counts=archive["counts"]
    base=population(root,spec["names"][0])
    ensure(np.array_equal(draws_for([base[i] for i in spec["parents"]],spec["repeats"],spec["seed"]),counts)
           and hexdigest(counts.astype("<i4").tobytes())==spec["counts_sha256"],"Resampling mismatch")
    weights=np.vstack([np.ones((1,counts.shape[1]),dtype=np.int32),counts])
    result=dict(source=filehash(folder/"summary.json"),fmt=fmt,scope=scope,arms={},changes={},
                code=filehash(Path(__file__)))
    previous={}
    for name in spec["names"]:
        out,effects=item(root,name,fmt,spec,weights)
        result["arms"][name]=out
        print(fmt,scope,name,"magnitude",[round(t["point"],3) for t in out["lexical"].values()],
              "rank",[round(out["ranks"][f]["auc"]["point"],4) for f in FACTORS],flush=True)
        for prior,values in previous.items():
            result["changes"][prior+"->"+name]={k:describe(values[k]-v) for k,v in effects.items()}
        previous[name]=effects
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("study")
    parser.add_argument("fmt",choices=("whole","segments"))
    opt=parser.parse_args()
    base=opt.root.resolve(strict=True)
    os.umask(0o077)
    dst=base/"assessment/effect-size-v1"/identifier(opt.study)/opt.fmt
    with lock(dst/".lock"):
        for lang in ("ALL","RU","EN"):
            seal(dst/(lang+".json"),analyze(base,opt.study,opt.fmt,lang))
