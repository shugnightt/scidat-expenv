"""Cross measured H releases with each G on exactly the same segment inventory for H."""
import argparse
import os
from pathlib import Path

import numpy as np
from measurement.statistics import tts_histogram
from pipeline.io import filehash, identifier, lock, read
from .assessment import ensure, statistics
from .independent_primary import scalar, same
from .paired_grid import members, verify_group
from .replication import seal
from .uncertainty import load

ID = "crossed-segment-measurements-v1"
METRICS = ("kl_tts","abs_delta","kl_shuffle","wasserstein","delta","forward","reverse")


def evaluate(h,g,cuts,*,available_delta=False):
    """Retain the original IDs even for the crossed measurements."""
    rows = h+g
    totals = statistics(rows)
    check = scalar(rows,available_delta=available_delta)
    ensure(all(same(totals[k],check[k]) for k in ("kl_tts","forward","reverse","delta",
                                                    "kl_shuffle","wasserstein")), "Scalar disagreement")
    levels = [[r["tts"] for r in population] for population in (h,g)]
    hist = tts_histogram(*levels,edges=cuts,alphas=(.5,))
    profile = hist["profiles"][0]
    return dict(kl_tts=profile["value"],forward=profile["forward"],reverse=profile["reverse"],
                abs_delta=abs(totals["delta"]),delta=totals["delta"],kl_shuffle=totals["kl_shuffle"],
                wasserstein=totals["wasserstein"],n_index=totals["n_index"],size=totals["n"],
                counts=[hist["counts_h"],hist["counts_g"]],own=totals["kl_tts"],means=totals["means"])


def decompose(values):
    """Rows are H, columns are G. The first release is the reference."""
    z = np.asarray(values,float)
    ensure(z.ndim==3 and z.shape[0]==z.shape[1]>=2 and z.shape[2]==len(METRICS)
           and np.isfinite(z).all(),"Expected a complete square")
    report = []
    for j in range(1,len(z)):
        total = z[0,0]-z[j,j]
        aligned = z[:,0]-z[:,j]
        h = ((z[0,0]-z[j,0])+(z[0,j]-z[j,j]))/2
        g = (aligned[0]+aligned[j])/2
        ensure(np.allclose(h+g,total,rtol=0,atol=2e-12),"Nonadditive decomposition")
        ensure(np.ptp(aligned[:,METRICS.index("delta")])<1e-11,"Signed shift does not cancel H")
        report.append(dict(official=total.tolist(),h=h.tolist(),g=g.tolist(),
                           aligned=aligned.tolist(),positive=(aligned>0).sum(axis=0).tolist(),
                           joint=int((aligned[:,:3]>0).all(axis=1).sum())))
    return report


def analyze(groups,cuts,*,available_delta=False):
    sides = [{label:[r for r in group if r["origin"]==label] for label in ("human","generated")}
             for group in groups]
    def inventory(items):
        return {(r["pair_id"],r["ordinal"]):r for r in items}
    ref = inventory(sides[0]["human"])
    ensure(ref and len(ref)==len(sides[0]["human"]),"Duplicate H")
    differences = []
    for group in sides:
        h = inventory(group["human"])
        ensure(h.keys()==ref.keys() and len(h)==len(group["human"]) and
               all(all(h[i][k]==ref[i][k] for k in ("lang","text_sha256","tokens","windows"))
                   for i in ref),"H not identical")
        d = dict(n=len(h),same_id=sum(h[i]["source_id"]==ref[i]["source_id"] for i in h))
        for key in ("tts","perturbation","shuffle"):
            v = np.asarray([abs(h[i][key]-ref[i][key]) for i in h])
            d[key] = dict(mean=float(v.mean()),maximum=float(v.max()),different=int(sum(v>1e-10)))
        differences.append(d)
    matrix = [[evaluate(a["human"],b["generated"],cuts,available_delta=available_delta) for b in sides] for a in sides]
    values = [[[pair[k] for k in METRICS] for pair in line] for line in matrix]
    return dict(h=differences,cells=matrix,contrasts=decompose(values))


def report(root,grid,*,available_delta=False):
    ensure(not available_delta or grid.startswith("available-delta-"),"Diagnostic ID required")
    dest = root/"assessment/paired-grid"/identifier(grid)
    roster = read(dest/"roster.json")
    names = roster["names"]
    parents,spec = members(root,names)
    ensure(all(roster[k]==v for k,v in spec.items()),"Different common parents")
    result = dict(arms=names,columns=list(METRICS),code=filehash(Path(__file__)),
                  grid=grid,roster=filehash(dest/"roster.json"),scopes={})
    inputs = [load(root/"assessment"/n/"segments") for n in names]
    signatures = {n:s["observations_sha256"] for n,(_,s) in zip(names,inputs,strict=True)}
    for scope in ("ALL","RU","EN"):
        path = dest/"segments"/scope
        doc = read(path/"summary.json")
        chosen = [p for p in parents if scope=="ALL" or p["lang"].upper()==scope]
        ensure(doc["names"]==names and doc["scope"]==scope and doc["fmt"]=="segments" and
               doc["parents"]==[p["source_id"] for p in chosen] and doc["inputs"]==signatures and
               doc["draws_sha256"]==filehash(path/"draws.npz"),"Grid or inputs changed")
        ids = set(doc["parents"])
        groups = [[r for r in rows if r["pair_id"] in ids] for rows,_ in inputs]
        verify_group(groups,chosen,"segments",spec["signature"],available_delta=available_delta)
        info = analyze(groups,np.asarray(doc["edges"]),available_delta=available_delta)
        for j,name in enumerate(names):
            old = doc["arms"][name]
            cell = info["cells"][j][j]
            ensure(cell["counts"]==old["counts"] and cell["size"]==old["native"]["n"] and
                   cell["n_index"]==old["native"]["n_index"] and same(cell["own"],old["native"]["kl_tts"])
                   and all(same(cell[k],old[k]) for k in ("forward","reverse","kl_tts")) and
                   all(same(cell[k],old["native"][k]) for k in ("delta","wasserstein","kl_shuffle")),
                   "Cannot replay original scores")
        result["scopes"][scope] = dict(info,source=filehash(path/"summary.json"),n=len(chosen))
        print(grid,scope,len(chosen),[c["joint"] for c in info["contrasts"]],"of",len(names),flush=True)
    seal(root/"assessment"/ID/(grid+".json"),result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("grids",nargs="+")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    for grid in args.grids:
        with lock(root/"assessment"/ID/(identifier(grid)+".lock")):
            report(root,grid)
