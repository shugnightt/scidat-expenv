"""Cross complete RU / EN whole-document arms without selecting individual responses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import BOOTSTRAP_SEED, ORIGINS, REPEATS, draws_for, make_schedule
from measurement.statistics import tts_histogram
from pipeline.analysis import balance, bin_edges
from pipeline.io import filehash, identifier, read
from .assessment import ensure, statistics
from .independent_primary import scalar
from .paired_grid import members, verify_group, asymmetry
from .paper_targets import table
from .replication import seal
from .uncertainty import load

KEYS = ("kl_tts", "delta", "kl_shuffle")
LANG = ("ru", "en")
VERSION = "whole-language-grid-16-v1"


def check(left, right):
    ensure(np.allclose(left, right, rtol=2e-10, atol=2e-12), "Independent score mismatch")


def native(rows):
    v = statistics(rows)
    ensure(v["n"] == [v["n_index"]]*2 and v["n"] == v["valid_delta"] == v["valid_tts"],
           "Incomplete language arm")
    return [v["n_index"], *[v[k] for k in KEYS]]


def inventory(root, plan):
    releases, masks, record = {}, {}, {}
    for family, spec in plan.items():
        names = spec["names"]
        ensure(len(set(names)) == len(names) and spec["base"] in names, "Invalid block")
        for key in names:
            ensure(key not in releases, "Duplicate run")
            rows, summary = load(root / "assessment" / identifier(key) / "whole")
            releases[key] = {}
            for scope in ("ALL", "RU", "EN"):
                part = [r for r in rows if scope == "ALL" or r["lang"].upper() == scope]
                got = native(part)
                ref = summary["metrics"][scope]
                check(got, [ref["n"][0], *[ref[k] for k in KEYS]])
                releases[key][scope] = got
            ensure(releases[key]["RU"][0] == releases[key]["EN"][0], "Not balanced")
            record[key] = summary["observations_sha256"]
        wide = [k for k in names if releases[k]["ALL"][0] >= 0.90 * spec["size"]]
        for tag, runs in [(family, names)] + ([(family+"+", wide)] if wide != names else []):
            ensure(spec["base"] in runs, "Reference unavailable")
            parents, info = members(root, runs)
            ensure(all(v["assigned"] == spec["size"] for v in info["arms"].values()), "Bad assignment")
            masks[tag] = dict(names=runs, base=spec["base"], n=len(parents),
                              signature=info["signature"], parents=parents)
    ensure(len({v["signature"] for v in masks.values()}) == 1, "Mixed protocols")
    return releases, masks, record


def restrict(ru, en):
    """Apply the standard deterministic language balancer before looking at outcomes."""
    pool = [dict(p) for lang, group in zip(LANG, (ru,en)) for p in group if p["lang"] == lang]
    balance(pool)
    parents = sorted((p for p in pool if p["status"] == "ok"), key=lambda p:p["source_id"])
    n = len(parents)
    for k in ("source_id", "duplicate_group", "sha256"):
        ensure(n == len({p[k] for p in parents}), "Repeated source")
    ensure(n >= 4 and sum(p["lang"] == "ru" for p in parents)*2 == n, "No shared roster")
    return parents


def read_block(root, spec, parents, lang):
    sub = [p for p in parents if p["lang"] == lang]
    ids = {p["source_id"] for p in sub}
    arms = {}
    for name in spec["names"]:
        rows, _ = load(root / "assessment" / name / "whole")
        arms[name] = [r for r in rows if r["source_id"] in ids]
    verify_group(list(arms.values()), sub, "whole", spec["signature"])
    return arms


def ordered(arms, ids):
    # All origins have precisely one measured row for every parent.
    indexes = [{(r["source_id"], r["origin"]): r for r in rows} for rows in arms.values()]
    return {k:np.array([[[d[i,o][k] for i in ids] for d in indexes] for o in ORIGINS],
                       dtype=float) for k in ("tts", "shuffle", "perturbation")}


def shuffle_terms(data, parents, weights):
    """Compute unnormalised KL numerators in all 128 orders, retaining alignment number."""
    h, g = data
    ensure(all(np.all((side >= 0) & (side <= 2)) for side in (h, g)), "Invalid cosine shift")
    check(h, np.broadcast_to(h[0], h.shape))
    size = int(weights[0].sum())
    ensure(np.all(weights.sum(axis=1) == size), "Different draw sizes")
    schedule = [make_schedule([dict(p,shuffle=x) for p,x in zip(parents,h[0])], weights.max(0), o)
                for o in ORIGINS]
    h, g = h[0]+1e-10, g+1e-10
    def positions(s, w):
        docs = s["documents"]
        use = w[docs] > s["copies"]
        order = s["order"]
        return docs[order[use[order]].reshape(128, size)]
    ln = np.log(g)
    terms = np.empty((len(weights),len(g),128))
    entropy = weights @ (h*np.log(h))
    for k, w in enumerate(weights):
        a,b = (positions(s,w) for s in schedule)
        terms[k] = entropy[k] - (ln[:,b] * h[a]).sum(axis=2)
    return (weights@h, weights@g.T, terms)


def combine_index(r, e, i, j):
    # p=h/H, q=g/G. Sum h log(h/g) across languages BEFORE normalisation or median.
    H, G = r[0]+e[0], r[1][:,i]+e[1][:,j]
    per_turn = (r[2][:,i]+e[2][:,j])/H[:,None] + np.log(G/H)[:,None]
    return np.median(np.maximum(per_turn,0.),axis=1)


def prepare(data, parents, w, fixed, flexible):
    """All per-language terms share the same parent multiplicities and grid."""
    bins = []
    for side in data["tts"]:
        columns = []
        for v in side:
            order = np.argsort(v)
            weights = w[:,order]
            cumulative = np.column_stack((np.zeros(len(w),dtype=int), weights.cumsum(1)))
            def freq(edges):
                idx = np.searchsorted(v[order],edges[:,1:-1],side="left")
                mid = np.take_along_axis(cumulative, idx, axis=1)
                return np.diff(np.column_stack((cumulative[:,0], mid, cumulative[:,-1])),axis=1)
            columns.append((freq(fixed[None,:]), freq(flexible)))
        bins.append(columns)
    shifts = [w@side.T for side in data["perturbation"]]
    terms = shuffle_terms(data["shuffle"], parents, w)
    support = [w @ side.T > 0 for side in data["shuffle"]]
    return bins, shifts, terms, support


def combine(r, e, i, j):
    # As in index_shuffle, each class needs positive raw mass across the pooled languages.
    for ru, en in zip(r[3], e[3]):
        ensure(np.all(ru[:, i] | en[:, j]), "Undefined shuffle draw: zero_raw_shuffle_mass")
    tts = []
    for mode in (0,1):
        a,b = [r[0][o][i][mode] + e[0][o][j][mode] for o in (0,1)]
        tts.append(asymmetry(a,b))
    h,g = [r[1][o][:,i]+e[1][o][:,j] for o in (0,1)]
    return np.column_stack((tts[0],np.log(h)-np.log(g),combine_index(r[2],e[2],i,j),tts[1]))


def frontier(x):
    """Non-dominated points in each resample. Equal values do not dominate."""
    out = np.ones(x.shape[:2],dtype=bool)
    for i, row in enumerate(x):
        better_equal = ((x[:,:,0] <= row[:,0]) & (x[:,:,1] <= row[:,1]) & (x[:,:,2] <= row[:,2]))
        better = ((x[:,:,0] < row[:,0]) | (x[:,:,1] < row[:,1]) | (x[:,:,2] < row[:,2]))
        out[i] = ~(better_equal & better).any(axis=0)
    return out


def describe(raw, pairs, base):
    idx = pairs.index(base)
    ref = np.asarray(list(table().values()))
    ensure(np.isfinite(raw).all(), "Undefined result")
    out = []
    for k,(ru,en) in enumerate(pairs):
        row = raw[k]
        out.append(dict(ru=ru,en=en,point=row[0,:3].tolist(),
                        bands=np.quantile(row[1:,:3],[.025,.5,.975],axis=0).tolist()))
    for mode,cols in (("fixed",[0,1,2]), ("adaptive",[3,1,2]), ("own",[4,1,2])):
        x = np.abs(raw[:,:,cols])
        front = frontier(x)
        for k, pair in enumerate(pairs):
            win = (x[k] < x[idx]).all(1)
            count = (x[k,:,None,:] < ref).all(2).sum(1)
            result = dict(front=bool(front[k,0]), on_front=int(front[k,1:].sum()),
                          joint=int(win[1:].sum()), reverse=int((x[k,1:] > x[idx,1:]).all(1).sum()),
                          published=int(count[0]), majority=int((count[1:]>=8).sum()),
                          q=np.quantile(x[idx,1:]-x[k,1:], [.025,.975],axis=0).tolist())
            if all((t,t) in pairs for t in pair) and pair[0] != pair[1]:
                a,b = [pairs.index((t,t)) for t in pair]
                both = (x[k] < np.minimum(x[a],x[b])).all(1)
                result.update(both=int(both[1:].sum()), both_point=bool(both[0]))
            out[k][mode] = result
    return out

def own_grid(u, v, weights):
    """Re-estimate an individual range for each bilingual method and draw."""
    w = np.column_stack(weights)
    x = np.column_stack((u, v))
    lo, hi = x.min(0), x.max(0)
    cuts = np.linspace(np.where(w,lo,np.inf).min(1), np.where(w,hi,-np.inf).max(1),13,axis=1)
    counts = []
    for side in x:
        order = np.argsort(side)
        cum = np.column_stack((np.zeros(len(w),dtype=int), w[:,order].cumsum(1)))
        idx = np.searchsorted(side[order],cuts[:,1:-1],side="left")
        mid = np.take_along_axis(cum,idx,axis=1)
        counts.append(np.diff(np.column_stack((cum[:,0],mid,cum[:,-1])),axis=1))
    return asymmetry(*counts)


def evaluate(root, folder, tag, mr, me):
    parents = restrict(mr["parents"],me["parents"])
    n = len(parents)
    arms = [read_block(root,spec,parents,lang) for spec,lang in zip((mr,me), LANG)]
    keys = list(product(*arms))
    baseline = (mr["base"],me["base"])
    groups = [[p for p in parents if p["lang"]==lang] for lang in LANG]
    data = [ordered(block,[p["source_id"] for p in ps]) for block,ps in zip(arms,groups)]
    w = np.vstack((np.ones(n,dtype=np.int32),draws_for(parents,REPEATS,BOOTSTRAP_SEED)))
    weights = [w[:,[p["lang"] == lang for p in parents]] for lang in LANG]
    values = np.concatenate([d["tts"].reshape(-1) for d in data])
    fixed = bin_edges(values,12)
    lo,hi = [],[]
    for d, ws in zip(data, weights):
        for v in d["tts"].reshape(-1,n//2):
            lo.append(np.min(np.where(ws>0,v,np.inf),axis=1))
            hi.append(np.max(np.where(ws>0,v,-np.inf),axis=1))
    flexible = np.linspace(np.min(lo,axis=0),np.max(hi,axis=0),13,axis=1)
    check(flexible[0],fixed)
    terms = [prepare(d,ps,ws,fixed,flexible) for d,ps,ws in zip(data,groups,weights)]
    raw = np.array([np.column_stack((combine(*terms,i,j),own_grid(
        data[0]["tts"][:,i],data[1]["tts"][:,j],weights)))
        for i,j in product(range(len(arms[0])),range(len(arms[1])))])
    del terms
    check(raw[:,0,0],raw[:,0,3])
    cells = describe(raw, keys, baseline)
    loc = {p["source_id"]:i for i,p in enumerate(parents)}
    local = {}
    for language, block in zip(LANG,arms):
        local[language] = {k:native(rows) for k,rows in block.items()}
    for k, (rn,en) in enumerate(keys):
        rows = arms[0][rn]+arms[1][en]
        h,g = [[r["tts"] for r in rows if r["origin"]==o] for o in ORIGINS]
        hist = tts_histogram(h,g,edges=fixed.tolist())["profiles"][0]
        check(hist["value"],raw[k,0,0])
        score = scalar(rows)
        check([score["delta"],score["kl_shuffle"]],raw[k,0,1:3])
        check(score["kl_tts"],raw[k,0,4])
        cells[k]["native"] = score["kl_tts"]
        cells[k]["directions"] = [hist["forward"], hist["reverse"]]
        if k in (0,len(keys)//2,len(keys)-1,keys.index(baseline)):
            check(native(rows)[1:], [score[key] for key in KEYS])
            for ix in (1,2,REPEATS):
                draw = [dict(r,occurrence=i) for r in rows for i in range(w[ix,loc[r["source_id"]]])]
                h,g = [[r["tts"] for r in draw if r["origin"]==o] for o in ORIGINS]
                for col,cuts in ((0,fixed),(3,flexible[ix])):
                    check(tts_histogram(h,g,edges=cuts.tolist())["profiles"][0]["value"],raw[k,ix,col])
                check(native(draw)[1:], raw[k,ix,[4,1,2]])
    np.savez_compressed(folder/(tag+".npz"), weights=w, values=raw)
    seal(folder/(tag+"-roster.json"),dict(parents=parents,columns=keys))
    result=dict(tag=tag,n=n,reference=baseline,edges=fixed.tolist(),languages=local,cells=cells,
                draws=filehash(folder/(tag+".npz")),roster=filehash(folder/(tag+"-roster.json")))
    seal(folder/(tag+".json"),result)
    print(tag,n,len(cells),"verified",flush=True)
    return result


def launch(root,plan,workers):
    folder = root/"assessment"/VERSION
    folder.mkdir(exist_ok=True)
    releases, masks, record = inventory(root,plan)
    meta = dict(version=VERSION,plan=plan,repeats=REPEATS,seed=BOOTSTRAP_SEED,
                releases=releases,observation_hashes=record,code=filehash(Path(__file__)))
    seal(folder/"input.json",meta)
    seal(folder/"blocks.json",masks)
    jobs = list(product(plan,plan))
    broad = [k+"+" if k+"+" in masks else k for k in plan]
    jobs.extend(t for t in product(broad,broad) if t not in jobs)
    print("inventory",len(releases),{k:g["n"] for k,g in masks.items()},len(jobs),flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        queued = {}
        for a,b in sorted(jobs,key=lambda p:p[0]!=p[1]):
            tag = a+"_"+b
            path = folder/(tag+".json")
            if path.exists():
                obj = read(path)
                ensure(obj["draws"]==filehash(folder/(tag+".npz")) and
                       obj["roster"]==filehash(folder/(tag+"-roster.json")),"Unverified restart")
                results[tag]=obj
            else:
                queued[tag]=pool.submit(evaluate,root,folder,tag,masks[a],masks[b])
        for tag,future in queued.items():
            results[tag]=future.result()
    path = folder/"language-grid-16.json"
    seal(path,dict(meta,blocks={t:results[t] for t in sorted(results)}))
    print("verified",len(results),sum(len(b["cells"]) for b in results.values()),
          path.stat().st_size,filehash(path),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("plan",type=Path)
    cli.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    args=cli.parse_args()
    os.umask(0o077)
    config=read(args.plan)
    for k in config:
        identifier(k)
    launch(args.root.resolve(strict=True),config,args.workers)
