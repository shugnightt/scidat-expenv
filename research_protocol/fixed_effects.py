"""Tests of writer changes against both preregistered controls on the identical parents."""
import argparse
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import draws_for, REPEATS, BOOTSTRAP_SEED
from pipeline.io import filehash, lock, read
from .assignment import FIXED, PARENT
from .paired_grid import members
from .replication import ensure, seal
from .uncertainty import bands, SCORES

STUDY = "grid-fixed48-v1"
REPORT = "writer-effects-48-v1"
ORDER = [PARENT, *[FIXED[t][0] for t in ("hint-absent","continuity","open-continuity","writer-repeat")]]
KEYS = (*SCORES, "wasserstein", "delta")
ALTERNATIVES = ("absent","linked","both")


def contrast(baseline, absent, linked, both):
    """The interaction is the extra reduction from linking when the hint is absent."""
    return dict(absent=baseline-absent, linked=baseline-linked, both=baseline-both,
                remove_hint=((baseline-absent)+(linked-both))/2,
                link_objects=((baseline-linked)+(absent-both))/2,
                interaction=(absent-both)-(baseline-linked))


def reductions(changes):
    point,draws = changes[0],changes[1:]
    return dict(point=point.tolist(),bands=[bands(y) for y in draws.T],
                down=(draws>0).sum(axis=0).tolist(),
                joint=int((draws[:,:3]>0).all(axis=1).sum()),
                reverse=int((draws[:,:3]<0).all(axis=1).sum()))


def compare(points,samples):
    ensure(points.shape==(5,len(KEYS)) and samples.ndim==3 and samples.shape[1:]==points.shape
           and np.isfinite(points).all() and np.isfinite(samples).all(),"Incomplete writer design")
    full = np.concatenate((points[None],samples))
    ensure((full[:,:,:4]>=0).all() and np.allclose(full[:,:,1],abs(full[:,:,4]),rtol=0,atol=1e-14),
           "Wrong absolute magnitudes or column ordering")
    c,a,b,ab,r = full.transpose(1,0,2)
    contrasts = [contrast(ctrl,a,b,ab) for ctrl in (c,r)]
    result = dict(repeat=reductions(c-r),both_controls={})
    for key,vals in zip(("original","repeat_control"),contrasts,strict=True):
        result[key] = {k:reductions(t) for k,t in vals.items()}
    for key in ALTERNATIVES:
        tests = np.stack([d[key][:,:3]>0 for d in contrasts],axis=1)
        joint = tests.all(axis=(1,2))
        checks = np.minimum(c[:,:3],r[:,:3])>full[:,ALTERNATIVES.index(key)+1,:3]
        ensure(np.array_equal(joint,checks.all(axis=1)), "Conjunction drift")
        result["both_controls"][key] = dict(point=bool(joint[0]),joint=int(joint[1:].sum()),
                                             marginal=checks[1:].sum(axis=0).tolist())
    return result


def resolve(root,fmt):
    dest = root/"assessment/paired-grid"/STUDY
    parents,spec = members(root, ORDER)
    roster = read(dest/"roster.json")
    ensure(roster["names"]==ORDER and all(roster[k]==v for k,v in spec.items()), "Roster drift")
    out = dict(roster=filehash(dest/"roster.json"), code=filehash(Path(__file__)),
               fmt=fmt, order=ORDER, columns=list(KEYS), repeats=REPEATS, scopes={})
    for scope in ("ALL","ru","en"):
        folder = dest/fmt/scope.upper()
        doc = read(folder/"summary.json")
        chosen = [p for p in parents if scope=="ALL" or p["lang"]==scope]
        ensure(doc["names"]==ORDER and doc["scope"]==scope.upper() and doc["fmt"]==fmt
               and doc["parents"]==[p["source_id"] for p in chosen]
               and doc["draws_sha256"]==filehash(folder/"draws.npz") and doc["repeats"]==REPEATS
               and doc["seed"]==BOOTSTRAP_SEED,"Expected a common stratified bootstrap")
        points = []
        for name in ORDER:
            base = root/"assessment"/name/fmt
            ensure(read(base/"summary.json")["observations_sha256"]==doc["inputs"][name]
                   ==filehash(base/"observations.jsonl"),"Observation table drift")
            a = doc["arms"][name]
            m = a["native"]
            points.append([a["kl_tts"],abs(m["delta"]),m["kl_shuffle"],a["w1"],m["delta"]])
        result = dict(summary=filehash(folder/"summary.json"), n=len(chosen), points=points)
        with np.load(folder/"draws.npz",allow_pickle=False) as data:
            ensure(np.array_equal(draws_for(chosen,REPEATS,BOOTSTRAP_SEED),data["counts"]), "Different draws")
            arrays = {k: data[k] for k in data.files if k!="counts"}
            for grid in ("fixed","adaptive"):
                keys = [("adaptive_tts" if grid=="adaptive" and k=="kl_tts" else k) for k in KEYS]
                samples = np.stack([np.stack([arrays[f"{j}_{k}"] for k in keys],axis=1)
                                    for j in range(len(ORDER))],axis=1)
                item = compare(np.array(points),samples)
                for name,k in zip(ORDER[1:],(*ALTERNATIVES,"repeat"),strict=True):
                    prior = doc["changes"][PARENT+"->"+name][grid]
                    check = item["repeat"] if k=="repeat" else item["original"][k]
                    ensure(check["joint"]==prior["joint"] and check["down"][:3]==prior["improves"]
                           and all(check["bands"][i]==prior["bands"][s] for i,s in enumerate(SCORES)),
                           "Original contrast did not reproduce")
                result[grid] = item
                print(fmt,scope,grid,len(chosen),[v["joint"] for v in item["both_controls"].values()])
        out["scopes"][scope.upper()] = result
    seal(root/"assessment"/REPORT/(fmt+".json"),out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("fmt",choices=("whole","segments"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"assessment"/REPORT/".lock"):
        resolve(root,args.fmt)
