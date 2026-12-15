"""Evaluate the matched draft and edited LLMTrace texts against the same source."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path

import numpy as np
from generation import originality as trace
from measurement.bootstrap import REPEATS, BOOTSTRAP_SEED
from measurement.statistics import tts_histogram
from pipeline.analysis import bin_edges
from pipeline.io import filehash, hexdigest, lock, read
from .assessment import ensure
from .independent_primary import scalar, same
from .paired_grid import grouped_bins, grid_scores, paired_shuffle
from .replication import seal
from .trace_chains import STUDY, ROLES, registry
from .trace_measure import collect
from .uncertainty import bands, compute, difference, persist

VER = "comparison-v1"


def reuse(x,y):
    runs = trace.maximal(x,y,trace.index(x,trace.SEED))
    return dict(longest=runs[0][2] if runs else 0,
                share10=trace.covered(runs,10)/len(y) if len(y) else None)


def describe(items):
    values = np.asarray(list(items),dtype=float)
    values = values[np.isfinite(values)]
    return dict(n=len(values),mean=float(values.mean()) if len(values) else None,
                quantiles=np.quantile(values,[.1,.5,.9]).tolist() if len(values) else None)


def study_texts(chains,texts):
    links = []
    for c in chains:
        parts = c["parts"]
        h,d,u = [trace.words(texts[r["key"]]) for r in parts]
        links.append(dict(topic=c["topic"],HD=reuse(h,d),HU=reuse(h,u),DU=reuse(d,u),
                          path10=trace.path_positions(h,d,u,10)/len(u) if u else None))
    result = dict(entries=links, path10=describe(t["path10"] for t in links),
                  source_visible=sum(t["human_also_present"] for t in chains),
                  same_model=sum(t["model_same"] for t in chains))
    for which in ("HD","HU","DU"):
        result[which] = dict(coverage=describe(t[which]["share10"] for t in links),
                             n10=sum(t[which]["longest"]>=10 for t in links),
                             n50=sum(t[which]["longest"]>=50 for t in links))
    for j,key in enumerate(ROLES):
        result[key] = dict(words=describe(t["parts"][j]["words"] for t in chains),
                           chars=describe(t["parts"][j]["chars"] for t in chains),
                           long=sum(t["parts"][j]["chars"]>5000 for t in chains),
                           models=dict(Counter(str(t["parts"][j]["model"]) for t in chains)),
                           tasks=dict(Counter(str(t["parts"][j]["scenario"]) for t in chains)))
    return result


def shared_draws(n):
    w = np.random.default_rng(BOOTSTRAP_SEED).multinomial(n,np.full(n,1/n),REPEATS)
    ensure((w.sum(1)==n).all() and (w>=0).all(),"Invalid topic draw")
    return w


def responses(values):
    """All jointly measured responses on the same topics, before TTS/shuffle eligibility."""
    ids = [i for i in range(len(values)) if all(x is not None for x in values[i])]
    if not ids:
        return dict(n=0)
    x = np.asarray([values[i] for i in ids],float)
    ensure(x.shape==(len(ids),3) and np.isfinite(x).all() and (x>=0).all(),"Bad perturbations")
    w = shared_draws(len(x))
    sampled = w @ x / len(x)
    point = x.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.log(sampled[:,0:1])-np.log(sampled[:,1:])
    ensure(min(point)>0, "Empty lexical contrast")
    delta = [math.log(point[0]/v) for v in point[1:]]
    return dict(n=len(x),means=point.tolist(),delta=delta,
                intervals=[bands(s) for s in d.T],change=bands(d[:,1]-d[:,0]),
                abs_gain=abs(delta[0])-abs(delta[1]), gain=bands(abs(d[:,0])-abs(d[:,1])))


def load_panel(area,plan,name,full):
    chains = plan["panels"][name]["roster"]
    shift = collect(area,plan,name,"shifts")
    windows = collect(area,plan,name,"windows") if full else [None]*len(shift)
    rows = []
    for i,c in enumerate(chains):
        triple = []
        for j,r in enumerate(c["parts"]):
            s,t = shift[3*i+j],windows[3*i+j]
            ensure(r["role"]==ROLES[j] and s["source_id"]==r["key"],"Mismatched parts")
            item = dict(s,pair_id=c["topic"],role=r["role"],scenario=c["parts"][1]["scenario"])
            if full:
                ensure(t["source_id"]==s["source_id"],"Measurement keys differ")
                item.update(tts=t["tts"],tokens=t["token_coverage"]["n_tokens"],
                            reasons=t["reasons"]+s["reasons"])
            triple.append(item)
        rows.append(triple)
    return rows


def early(data):
    result = {}
    tasks = set(t[1]["scenario"] for t in data)
    for task in ["all",*sorted(tasks)]:
        chosen = [t for t in data if task=="all" or t[1]["scenario"]==task]
        values = [[r["perturbation"] for r in t] for t in chosen]
        result[task] = dict(assigned=len(chosen),**responses(values))
    return result


def complete(data):
    required = ("tts","perturbation","shuffle")
    good, missing = [], {}
    for triple in data:
        ensure(len(triple)==3 and len({r["pair_id"] for r in triple})==1,"Broken link")
        reasons = {r["role"]:r["reasons"] for r in triple if any(r[k] is None for k in required)}
        if reasons:
            ensure(all(reasons.values()),"Undefined without a cause")
            missing[triple[0]["pair_id"]] = reasons
        else:
            good.append(triple)
    ensure(len(good)+len(missing)==len(data),"Unexplained loss")
    return good, missing


def joint(data):
    good, missing = complete(data)
    index = {t[0]["pair_id"]:i for i,t in enumerate(good)}
    ensure(len(good)==len(index)>=2,"Too few distinct whole topics")
    groups = [[r for t in good for r in (t[0],t[j])] for j in (1,2)]
    ensure(all(len({r["source_id"] for r in g})==len(g) for g in groups),"Repeated identities")
    counts = shared_draws(len(good))
    cuts = bin_edges([r["tts"] for group in groups for r in group], 12)
    sides = [grouped_bins(group,index,cuts) for group in groups]
    grids, scores = grid_scores(sides,counts)
    out = dict(topics=list(index),missing=missing,assigned=len(data),common=len(index),
               repeats=REPEATS,seed=BOOTSTRAP_SEED,edges=cuts.tolist(),arms={},
               topic_weights=hexdigest(counts.astype("<i4").tobytes()))
    arrays = dict(counts=counts)
    draws = []
    for label,group,pair,(fixed,adaptive) in zip(ROLES[1:],groups,sides,scores,strict=True):
        links = [index[r["pair_id"]] for r in group]
        point, samples = compute(group,counts[:,links])
        raw = scalar(group)
        ensure(all(same(point[k],v) for k,v in raw.items() if k!="auc_greater"),"Scalar disagreement")
        for it in (0,1,REPEATS-1):
            values = [np.repeat(x,counts[it,parent]) for x,parent,_ in pair]
            for bounds,expected in ((cuts,fixed),(grids[it],adaptive)):
                h = tts_histogram(*values,edges=bounds,alphas=(0.5,))
                ensure(same(h["profiles"][0]["value"],expected[it]),"Common bin discrepancy")
        hist = tts_histogram(*(x for x,_,_ in pair),edges=cuts,alphas=(0.5,))
        metric = hist["profiles"][0]
        samples = dict(samples, native_tts=samples["kl_tts"], native_adaptive=samples["adaptive_tts"],
                       kl_tts=fixed,adaptive_tts=adaptive)
        draws.append(samples)
        arrays.update({label+"_"+k:v for k,v in samples.items()})
        out["arms"][label] = dict(native=point, forward=metric["forward"], reverse=metric["reverse"],
                                  kl_tts=metric["value"], jsd=metric["jsd"], w1=hist["wasserstein"],
                                  paired_shuffle=paired_shuffle(group),auc=raw["auc_greater"],
                                  counts=[hist["counts_h"],hist["counts_g"]],
                                  bands={k:bands(v) for k,v in samples.items()})
    out["changes"] = {name:difference(*(dict(x,kl_tts=x[key]) for x in draws))
                      for name,key in (("fixed","kl_tts"),("adaptive","adaptive_tts"),
                                       ("native","native_adaptive"))}
    return out,arrays


def report(area,plan,texts,name,full):
    dest = area/name/VER
    data = load_panel(area,plan,name,full)
    source = area/name/"shifts"/"receipt.json"
    preliminary = dict(name=name,plan=filehash(area/"plan.json"),shifts=filehash(source),
                       implementation=filehash(Path(__file__)),overlap=filehash(Path(trace.__file__)),
                       description=study_texts(plan["panels"][name]["roster"],texts),response=early(data))
    with lock(dest/".lock"):
        seal(dest/"lexical.json",preliminary)
        for task,d in preliminary["response"].items():
            print(name,task,d["assigned"],d["n"],d.get("delta"),d.get("abs_gain"),flush=True)
        if not full:
            return
        summary, arrays = joint(data)
        summary.update(lexical=filehash(dest/"lexical.json"),name=name,
                       windows=filehash(area/name/"windows"/"receipt.json"))
        if (dest/"summary.json").exists():
            stored = read(dest/"summary.json")
            ensure(filehash(dest/"draws.npz")==stored["draws_sha256"] and
                   all(stored[k]==v for k,v in summary.items()),"Changed outcome")
            with np.load(dest/"draws.npz",allow_pickle=False) as saved:
                ensure(set(saved.files)==set(arrays) and
                       all(np.array_equal(saved[k],v,equal_nan=True) for k,v in arrays.items()),
                       "Changed bootstrap")
        else:
            persist(dest,summary,arrays)
        for label,v in summary["arms"].items():
            print(name,summary["common"],label,v["kl_tts"],v["native"]["delta"],
                  v["native"]["kl_shuffle"],v["w1"],flush=True)
        print(name,{k:r["joint"] for k,r in summary["changes"].items()},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("phase",choices=["lexical","full"])
    parser.add_argument("--panel")
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    os.umask(0o077)
    area = root/"assessment"/STUDY
    plan = read(area/"plan.json")
    fresh,texts = registry(root)
    ensure(all(plan[k]==v for k,v in fresh.items()) and
           plan["implementation"]==filehash(Path(__file__).with_name("trace_measure.py")),
           "Chain registration changed")
    ensure(opt.panel is None or opt.panel in plan["panels"],"Unknown panel")
    for name in plan["panels"]:
        if not opt.panel or opt.panel==name:
            report(area,plan,texts,name,opt.phase=="full")


if __name__=="__main__":
    main()
