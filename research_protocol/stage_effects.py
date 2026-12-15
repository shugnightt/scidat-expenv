"""Cross the registered notes and author instructions on the very same bootstrap draws."""
import argparse
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import draws_for, REPEATS, BOOTSTRAP_SEED
from pipeline.io import filehash, lock, read
from .fixed_effects import reductions
from .paired_grid import grouped_bins, members, verify_group
from .replication import ensure, seal
from .stage_design import PLAIN, OLD, DESIGN
from .uncertainty import SCORES, load

STUDY = "grid-stages55-v1"
REPORT = "stage-effects-55-v1"
ORDER = [PLAIN, OLD, DESIGN["notes-plain"][0], DESIGN["task-detailed"][0]]
KEYS = (*SCORES, "wasserstein", "delta", "forward", "reverse")


def directed(left,right):
    """Directed KL on each row of paired histograms. Keep asymmetry distinct."""
    ensure(left.shape==right.shape and left.shape[1]==12 and (left>=0).all() and (right>=0).all()
           and (left.sum(axis=1)>0).all() and (right.sum(axis=1)>0).all(), "Bad histogram")
    p,q = [(x+0.5)/(x.sum(axis=1,keepdims=True)+6) for x in (left,right)]
    return np.maximum(0,np.column_stack([np.sum(a*np.log(a/b),axis=1) for a,b in ((p,q),(q,p))]))


def directed_draws(groups,weights,adaptive):
    """Recover directed profiles. The primary three scores are always read from paired_grid."""
    if not adaptive:
        return [directed(*(weights @ m for _,_,m in pair)) for pair in groups]
    minima,maxima = [],[]
    for pair in groups:
        for x,parent,_ in pair:
            active = weights[:,parent]>0
            ensure(active.any(axis=1).all(),"Missing side")
            a = np.broadcast_to(x,active.shape)
            minima.append(np.where(active,a,np.inf).min(axis=1))
            maxima.append(np.where(active,a,-np.inf).max(axis=1))
    lo,hi = np.min(minima,axis=0),np.max(maxima,axis=0)
    cuts = np.linspace(lo,np.where(hi>lo,hi,lo+1),13,axis=1)[:,1:-1]

    def histogram(side):
        x,parent,_ = side
        order = np.argsort(x)
        sums = np.cumsum(weights[:,parent[order]],axis=1)
        ends = np.searchsorted(x[order],cuts,side="left")
        prefix = np.column_stack((np.zeros(len(sums),dtype=int),sums))
        below = np.take_along_axis(prefix,ends,axis=1)
        return np.diff(np.column_stack((prefix[:,0],below,sums[:,-1])),axis=1)
    return [directed(*map(histogram,pair)) for pair in groups]


def compare(points,samples):
    ensure(points.shape==(4,len(KEYS)) and samples.ndim==3 and samples.shape[1:]==points.shape,
           "Missing cell or column")
    x = np.concatenate((points[None],samples))
    ensure(np.isfinite(x).all() and (x[:,:,:4]>=0).all() and (x[:,:,5:]>=0).all()
           and np.allclose(x[:,:,1],abs(x[:,:,4]),rtol=0,atol=1e-14)
           and np.allclose(x[:,:,0],abs(x[:,:,5]-x[:,:,6]),rtol=0,atol=2e-13),"Metric identity failed")
    # TP = task with plain writer, ND = notes with detailed writer.
    tp,nd,np_,td = x.transpose(1,0,2)
    changes = dict(diagonal=tp-nd, notes_plain=tp-np_, notes_detailed=td-nd,
                   detailed_task=tp-td, detailed_notes=np_-nd)
    changes.update(notes_mean=(changes["notes_plain"]+changes["notes_detailed"])/2,
                   detailed_mean=(changes["detailed_task"]+changes["detailed_notes"])/2,
                   interaction=changes["notes_detailed"]-changes["notes_plain"])
    ensure(np.allclose(changes["interaction"],changes["detailed_notes"]-changes["detailed_task"],
                       atol=2e-14,rtol=0),"Inconsistent factorial contrast")
    out = dict(effects={k:reductions(v) for k,v in changes.items()},alternatives={})
    for name,candidate in zip(ORDER[2:],(np_,td),strict=True):
        a,b = tp-candidate,nd-candidate
        both = (a[:,:3]>0) & (b[:,:3]>0)
        joint = both.all(axis=1)
        ensure(np.array_equal(joint,(np.minimum(tp[:,:3],nd[:,:3])>candidate[:,:3]).all(axis=1)),
               "Joint event changed")
        out["alternatives"][name] = dict(vs_plain=reductions(a),vs_old=reductions(b),
                                         dominates=bool(joint[0]),joint=int(joint[1:].sum()),
                                         marginal=both[1:].sum(axis=0).tolist())
    for axis,keys,indices,sign in (("notes_proximity",("notes_plain","notes_detailed"),[3,5,6],1),
                                   ("task_shift",("notes_plain","notes_detailed"),[1],-1),
                                   ("plain_shift",("detailed_task","detailed_notes"),[1],-1)):
        mask = np.stack([sign*changes[k][:,indices]>0 for k in keys],axis=1).all(axis=(1,2))
        out[axis] = dict(point=bool(mask[0]),joint=int(mask[1:].sum()))
    return out


def resolve(root,fmt):
    dest = root/"assessment/paired-grid"/STUDY
    parents,spec = members(root, ORDER)
    roster = read(dest/"roster.json")
    ensure(roster["names"]==ORDER and all(roster[k]==v for k,v in spec.items()), "Roster drift")
    out = dict(roster=filehash(dest/"roster.json"), code=filehash(Path(__file__)),
               fmt=fmt, order=ORDER, columns=list(KEYS), repeats=REPEATS, scopes={})
    rows = {name:load(root/"assessment"/name/fmt) for name in ORDER}
    for scope in ("ALL","ru","en"):
        folder = dest/fmt/scope.upper()
        doc = read(folder/"summary.json")
        chosen = [p for p in parents if scope=="ALL" or p["lang"]==scope]
        index = {p["source_id"]:i for i,p in enumerate(chosen)}
        ensure(doc["names"]==ORDER and doc["scope"]==scope.upper() and doc["fmt"]==fmt
               and doc["parents"]==list(index) and doc["signature"]==spec["signature"]
               and doc["draws_sha256"]==filehash(folder/"draws.npz") and doc["repeats"]==REPEATS
               and doc["seed"]==BOOTSTRAP_SEED,"Expected a common stratified bootstrap")
        points,groups = [],[]
        subset = [[r for r in rows[name][0] if r["pair_id"] in index] for name in ORDER]
        verify_group(subset,chosen,fmt,doc["signature"])
        for name,group in zip(ORDER,subset,strict=True):
            ensure(rows[name][1]["observations_sha256"]==doc["inputs"][name],"Input drift")
            a = doc["arms"][name]
            m = a["native"]
            points.append([a["kl_tts"],abs(m["delta"]),m["kl_shuffle"],a["w1"],m["delta"],a["forward"],a["reverse"]])
            side = grouped_bins(group,index,np.asarray(doc["edges"]))
            ensure([c.sum(axis=0).tolist() for _,_,c in side]==a["counts"],"Incorrect histogram")
            groups.append(side)
        result = dict(summary=filehash(folder/"summary.json"), n=len(chosen), points=points)
        with np.load(folder/"draws.npz",allow_pickle=False) as data:
            weights = data["counts"]
            ensure(np.array_equal(draws_for(chosen,REPEATS,BOOTSTRAP_SEED),weights), "Different draws")
            arrays = {k:data[k] for k in data.files if k!="counts"}
            for grid in ("fixed","adaptive"):
                keys = [("adaptive_tts" if grid=="adaptive" and k=="kl_tts" else k) for k in KEYS[:5]]
                parts = directed_draws(groups,weights,grid=="adaptive")
                samples = np.stack([np.column_stack([*[arrays[f"{j}_{k}"] for k in keys],pair])
                                    for j,pair in enumerate(parts)],axis=1)
                item = compare(np.array(points),samples)
                for name,k in zip(ORDER[1:],("diagonal","notes_plain","detailed_task"),strict=True):
                    prior = doc["changes"][PLAIN+"->"+name][grid]
                    check = item["effects"][k]
                    ensure(check["joint"]==prior["joint"] and check["down"][:3]==prior["improves"]
                           and all(check["bands"][i]==prior["bands"][s] for i,s in enumerate(SCORES)),
                           "Original contrast did not reproduce")
                result[grid] = item
                print(fmt,scope,grid,len(chosen),[v["joint"] for v in item["alternatives"].values()],
                      *[item[k]["joint"] for k in ("notes_proximity","task_shift","plain_shift")])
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
