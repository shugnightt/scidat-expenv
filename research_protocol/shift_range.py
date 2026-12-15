"""What can mixing complete writing procedures achieve in the mean response to word replacement?"""
import argparse
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import BOOTSTRAP_SEED, ORIGINS, REPEATS, draws_for
from pipeline.io import filehash, identifier, lock, read
from .joint_support import SIDES, VERSION
from .paired_grid import members, verify_group
from .replication import seal, ensure
from .uncertainty import bands, load

ID = "response-range-v1"


def envelope(h,g,groups,w):
    """Lower bound for |log E H - log E G|, allowing arbitrary weights within each group.

    A row means a draw (first row is the point). Columns of g are the arms.
    Neither an individual winner nor any synthetic list of pairs is produced.
    """
    ensure(g.ndim==2 and h.shape==groups.shape==(len(g),) and w.ndim==2 and w.shape[1]==len(g)
           and np.isfinite(g).all() and np.isfinite(h).all() and (h>=0).all() and (g>=0).all()
           and (w>=0).all() and np.all(w.sum(axis=1)==len(g)), "Incomplete inputs")
    values = []
    sizes = []
    for label in sorted(set(groups)):
        pick = groups==label
        local = w[:,pick]
        ensure(np.all(local.sum(axis=1)==pick.sum()),"Strata vary in size")
        values.append(local @ g[pick]/len(h))
        sizes.append(int(pick.sum()))
    block = np.stack(values,axis=1)
    means = block.sum(axis=1)
    human = w @ h/len(h)
    ensure((human>0).all() and (means>0).all(), "Undefined shift")
    delta = np.log(human[:,None])-np.log(means)
    output = dict(delta=delta,h=human,g=means,sizes=sizes)
    for k,buckets in (("uniform",means[:,None,:]),("length",block)):
        lo = buckets.min(axis=2).sum(axis=1)
        hi = buckets.max(axis=2).sum(axis=1)
        closest = np.clip(human,lo,hi)
        output[k] = abs(np.log(human)-np.log(closest))
        output[k+"_range"] = np.column_stack((lo,hi))
    ensure(np.all(output["length"]<=output["uniform"]+1e-13)
           and np.all(output["uniform"]<=abs(delta).min(axis=1)+1e-13),"Attainable range")
    return output


def exposure(rows,ids,side):
    by_id = {r["pair_id"]:r["perturbation"] for r in rows if r["origin"]==side}
    ensure(len(by_id)==len(ids),"Incomplete pair")
    return np.array([by_id[i] for i in ids],dtype=float)


def describe(interval):
    r = dict(sizes=interval["sizes"],human=float(interval["h"][0]),generated=interval["g"][0].tolist(),
             signed=interval["delta"][0].tolist())
    for k in ("uniform","length"):
        a = interval[k]
        lo,hi = interval[k+"_range"].T
        r[k] = dict(point=float(a[0]),response=[float(lo[0]),float(hi[0])],
                    zero_possible=int((a[1:]==0).sum()),bands=bands(a[1:]))
    return r


def distribution(folder,key):
    ensure(filehash(folder/"summary.json")==key,"Changed draw inputs")
    summary = read(folder/"summary.json")
    ensure(filehash(folder/"draws.npz")==summary["draws_sha256"],"Changed draws")
    with np.load(folder/"draws.npz",allow_pickle=False) as archive:
        x = archive["delta"]
        ensure(x.shape==(REPEATS,) and np.allclose(abs(x),archive["abs_delta"],atol=0,rtol=0),"Draw integrity")
        return x


def audit(root,study):
    base = root/"assessment"/VERSION
    folder = base/study
    plans = [read(folder/w/"plan.json") for w in SIDES]
    names = plans[0]["names"]
    parents,roster = members(root,names)
    n = len(parents)//2
    ensure(len(names)>1 and all(p["names"]==names and p["roster"]==roster and p["n"]==n
                              and p["repeats"]==REPEATS for p in plans),"Mismatched panels")
    data = [load(root/"assessment"/a/"whole")[0] for a in names]
    result = dict(study=study,arms=names,n=n,repeats=REPEATS,code=filehash(Path(__file__)),
                  scopes={},comparisons={})
    spans = {}
    for lang in ("ru","en"):
        chosen = [p for p in parents if p["lang"]==lang]
        ids = [p["source_id"] for p in chosen]
        present = set(ids)
        rows = [[r for r in d if r["pair_id"] in present] for d in data]
        ensure(len(ids)==n and len(present)==n,"Changed language balance")
        verify_group(rows,chosen,"whole",roster["signature"])
        h = exposure(rows[0],ids,ORIGINS[0])
        g = np.column_stack([exposure(part,ids,ORIGINS[1]) for part in rows])
        groups = np.array([p["quintile"] for p in chosen])
        draws = draws_for(chosen,REPEATS,BOOTSTRAP_SEED)
        span = envelope(h,g,groups,np.vstack((np.ones(n,dtype=int),draws)))
        summary = describe(span)
        spans[lang] = span
        result["scopes"][lang] = summary
        print(study,lang,n,summary["sizes"],*[round(x,6) for x in summary["signed"]],
              *[round(summary[k]["point"],6) for k in ("uniform","length")],flush=True)
    for which in SIDES:
        f = folder/which
        report = read(f/"report.json")
        ensure(report["plan"]==filehash(f/"plan.json"),"Changed public comparison")
        targets = {}
        checked = set()
        for slug,ref in report["tracks"].items():
            if not ref["admitted"]:
                continue
            lang = ref["registered"]["language"].lower()
            span = spans[lang]
            ext = abs(distribution(base/"cache"/which/str(n)/identifier(slug),ref["draws"]))
            ensure(np.isfinite(ext).all(),"Missing reference draws")
            if lang not in checked:
                for j,arm in enumerate(names):
                    known = distribution(folder/"panel"/lang/arm,ref["methods"][arm]["panel_sha256"])
                    ensure(np.allclose(known,span["delta"][1:,j],rtol=0,atol=2e-13),
                           "Equal-language paired resampling did not reproduce")
                checked.add(lang)
            votes = {}
            for k in ("uniform","length"):
                x = span[k]
                votes[k] = dict(conditional=int((ext>x[0]).sum()),both=int((ext>x[1:]).sum()))
            targets[slug] = votes
            print(which,slug,votes["uniform"]["both"],votes["length"]["both"],flush=True)
        result["comparisons"][which] = dict(report=filehash(f/"report.json"),tracks=targets)
    seal(root/"assessment"/ID/(study+".json"),result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("studies",nargs="+")
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    os.umask(0o077)
    for study in args.studies:
        with lock(base/"assessment"/ID/(identifier(study)+".lock")):
            audit(base,study)
