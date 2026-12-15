"""Audit the contribution of language shares, segment counts and parent support to signed shift."""
import argparse
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import BOOTSTRAP_SEED, ORIGINS, REPEATS, draws_for
from pipeline.io import filehash, identifier, lock, read
from .paired_grid import members, verify_group
from .replication import seal, ensure
from .uncertainty import load, bands


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def parts(means, mass, by_parent, joint):
    """Two paths. (i) Average the two possible reference compositions.
    (ii) Standardize to half of each language, then equal parents, then common parents.
    """
    def log_mean(x, w):
        with np.errstate(divide="ignore", invalid="ignore"):
            avg = ratio((x*w).sum(axis=1), w.sum(axis=1))
            return np.log(np.where(avg > 0, avg, np.nan))

    h,g = means
    mh, mg = mass
    a,b,c,d = [log_mean(z,w) for z,w in ((h,mh),(h,mg),(g,mh),(g,mg))]
    comp = ((a-b)+(c-d))/2
    raw = a-d
    fixed = np.ones_like(mh)

    def even(values):
        return log_mean(values[0], fixed)-log_mean(values[1], fixed)
    uniform, parent, matched = map(even, (means,by_parent,joint))
    out = dict(original=raw, composition=comp, within=((a-c)+(b-d))/2,
               equal_language=uniform, equal_parent=parent, matched_parent=matched,
               language=raw-uniform, multiplicity=uniform-parent, support=parent-matched)
    complete = np.isfinite(comp+out["within"])
    ensure(np.allclose(raw[complete], (comp+out["within"])[complete], atol=1e-12, rtol=0),
           "Composition identity")
    ok = np.isfinite(matched) & np.isfinite(uniform) & np.isfinite(parent) & np.isfinite(raw)
    ensure(np.allclose(raw[ok],(out["language"]+out["multiplicity"]+out["support"]+matched)[ok],
                       atol=1e-12,rtol=0), "Support identity")
    return out


def statistics(groups, parents, counts):
    index = {x["source_id"]:i for i,x in enumerate(parents)}
    common = set.intersection(*[{r["pair_id"] for r in rows if r["origin"]==o}
                                for rows in groups for o in ORIGINS])
    selected = np.array([s in common for s in index])
    w = np.vstack((np.ones(len(index)),counts))
    outcomes, coverage = [], []
    for rows in groups:
        cells, report = [], {}
        for origin in ORIGINS:
            cell = []
            for lang in ("ru","en"):
                records = [r for r in rows if r["origin"]==origin and r["lang"]==lang]
                link = [index[r["pair_id"]] for r in records]
                n = np.bincount(link,minlength=len(index))
                total = np.bincount(link,weights=[r["perturbation"] for r in records],minlength=len(index))
                mean = total/np.maximum(n,1)
                mass = w@n
                avg = ratio(w@total, mass)
                paired = selected & (n>0)
                all_parents = ratio(w@mean, w@(n>0))
                support = ratio(w@(mean*paired), w@paired)
                cell.append((avg,mass,all_parents,support))
                report[origin+"_"+lang] = dict(rows=len(records), parents=int((n>0).sum()),
                                                 common=int(paired.sum()), mean=float(avg[0]))
            cells.append([np.column_stack(z) for z in zip(*cell,strict=True)])
        outcomes.append(parts(*zip(*cells,strict=True)))
        coverage.append(report)
    return outcomes, coverage


def summary(data):
    ensure(all(np.isfinite(s[0]) for s in data.values()), "Missing original support")
    return {k:dict(value=float(v[0]), draws=bands(v[1:])) for k,v in data.items()}


def study(root, dest, names, fmt, grid=None):
    parents, spec = members(root,names)
    chosen = {p["source_id"] for p in parents}
    counts = draws_for(parents,REPEATS,BOOTSTRAP_SEED)
    groups, signatures = [], {}
    for name in names:
        rows, src = load(root/"assessment"/name/fmt)
        signatures[name] = src["observations_sha256"]
        groups.append([r for r in rows if r["pair_id"] in chosen])
    verify_group(groups,parents,fmt,spec["signature"])
    data, coverage = statistics(groups,parents,counts)
    report = dict(code=filehash(Path(__file__)), inputs=signatures, names=names, fmt=fmt,
                  parents=[p["source_id"] for p in parents], seed=BOOTSTRAP_SEED,
                  arms={},changes={},grid=grid)
    if grid:
        src = root/"assessment/paired-grid"/identifier(grid)/fmt/"ALL"
        doc = read(src/"summary.json")
        ensure(doc["inputs"]==signatures and doc["parents"]==report["parents"] and doc["names"]==names
               and doc["draws_sha256"]==filehash(src/"draws.npz"), "Not the same panel")
        report["source"] = filehash(src/"summary.json")
        with np.load(src/"draws.npz",allow_pickle=False) as packed:
            ensure(np.array_equal(packed["counts"],counts), "Bad bootstrap")
            for j,name in enumerate(names):
                ref = np.r_[doc["arms"][name]["native"]["delta"],packed[f"{j}_delta"]]
                ensure(np.allclose(ref,data[j]["original"],rtol=0,atol=1e-12,equal_nan=True),
                       "Raw estimate or repeat did not reproduce")
    else:
        ensure(len(names)==1 and len(parents)==spec["arms"][names[0]]["official"], "Missing official parents")
        ensure(abs(src["metrics"]["ALL"]["delta"]-data[0]["original"][0])<1e-12, "Unpaired arithmetic")
    for j,(name,record) in enumerate(zip(names,data,strict=True)):
        if fmt=="whole":
            ensure(all(np.nanmax(abs(record[k]))<1e-12 for k in
                       ("language","multiplicity","support","composition")), "Bilingual whole imbalance")
        report["arms"][name] = dict(coverage=coverage[j], estimates=summary(record))
        if j:
            report["changes"][name] = summary({k:v-data[0][k] for k,v in record.items()})
        print(fmt,name,len(parents),"raw, composition, within, even, parent, common",
              *(round(float(record[k][0]),6) for k in ("original","composition","within","equal_language",
                                                        "equal_parent","matched_parent")),flush=True)
    seal(dest/(fmt+".json"),report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--arm")
    selector.add_argument("--grid")
    parser.add_argument("--formats",nargs="+",choices=("whole","segments"),default=["whole","segments"])
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    directory = root/"assessment/shift-mix-v1"/identifier(args.arm or args.grid)
    arms = [identifier(args.arm)] if args.arm else read(root/"assessment/paired-grid"/args.grid/"roster.json")["names"]
    with lock(directory/".lock"):
        for fmt in args.formats:
            study(root,directory,arms,fmt,args.grid)
