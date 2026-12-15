"""Audit LLMTrace under the primary procedure with pre-existing measured rows."""
import argparse
from bisect import bisect_right
from collections import Counter
import math
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import REPEATS
from measurement.statistics import tts_histogram
from pipeline.io import filehash, hexdigest, lock, read
from research_reproduction.sampling import stream_jsonl
from .assessment import ensure, statistics
from .compare_registry import external
from .joint_support import reconcile, SIDES
from .replication import seal
from .trace_decomposition import PROMPTS, SOURCE
from .uncertainty import load, bands

STUDY = "trace-composition-v1"
LIMITS = (50, 100, 200, 300, 500)
FACTORS = (("domain",), ("size",), ("domain","size"))
LANGUAGE = {"en":"eng","ru":"ru"}
SEED = 2026121503


def pinned(root, lang):
    slug = "llmtrace-"+lang
    raw = root/"external/sources"/slug/"test.jsonl"
    ref = read(SOURCE)["tracks"][slug]["test_file_sha256"]["test.jsonl"]
    ensure(filehash(raw) == ref, "Wrong LLMTrace snapshot")
    return raw, ref


def enriched(root, selection, lang, metadata):
    slug = "llmtrace-"+lang
    info, _ = reconcile(root,selection,slug,metadata)
    rows, _ = load(root/"assessment"/selection/slug)
    by_id = {r["source_id"]:r for r in rows}
    raw, sha = pinned(root, lang)
    attached = 0
    for i, x in enumerate(stream_jsonl(raw),1):
        key = slug+"/test.jsonl:"+str(i)
        if key not in by_id:
            continue
        r = by_id[key]
        ai = r["origin"]=="generated"
        p = x["prompt_type"]
        ensure(x["lang"]==LANGUAGE[lang] and x["label"]==("ai" if ai else "human")
               and str(r["topic_id"])==str(x["topic_id"]) and x["topic_id"] is not None
               and (p in PROMPTS if ai else p is None)
               and hexdigest(x["text"].encode())==r["text_sha256"],"Native row mismatch")
        words = len(x["text"].split())
        r.update(domain=x["data_type"],scenario=p or "human",model=x["model"],
                 words=words,chars=len(x["text"]),size=str(bisect_right(LIMITS,words)))
        attached += 1
    ensure(attached==len(by_id)==len(rows)==1000, "Unlinked metadata")
    return rows, dict(registry=info,snapshot=sha)


def ratio(h, g):
    return math.log(h/g) if h>0 and g>0 else None


def centred(x, others):
    """Signed additive contributions of disjoint generator scenarios to raw log ratio."""
    n = sum(len(v) for v in others.values())
    g = math.fsum(math.fsum(v) for v in others.values())/n
    value = ratio(x,g)
    ensure(value is not None, "Nonpositive average")
    scale = math.log1p((x-g)/g)/(x-g) if x!=g else 1/g
    parts = {k:scale*(x*len(v)-math.fsum(v))/n for k,v in others.items()}
    ensure(math.isclose(math.fsum(parts.values()),value,abs_tol=1.e-13), "Nonadditive contributions")
    return parts


def describe(h, g, edges):
    def stats(x):
        return dict(n=len(x), median_words=float(np.median([r["words"] for r in x])),
                    long=sum(r["chars"]>5000 for r in x),
                    tts=sum(r["tts"] is not None for r in x),
                    changes=sum(r["perturbation"] is not None for r in x),
                    mean=float(np.mean([r["perturbation"] for r in x if r["perturbation"] is not None]))
                         if any(r["perturbation"] is not None for r in x) else None)
    a,b = stats(h),stats(g)
    bins = tts_histogram(*([r["tts"] for r in x if r["tts"] is not None] for x in (h,g)),edges=edges)
    z = bins["profiles"][0]
    return dict(h=a,g=b,delta=ratio(a["mean"] or 0, b["mean"] or 0),
                kl=z["value"],forward=z["forward"],reverse=z["reverse"],w1=bins["wasserstein"])


def response(w, val, mask):
    return (w[:,mask] @ val[mask]) / w[:,mask].sum(1)


def logdiff(x,y):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.log(x)-np.log(y)


def overlap(values, w, human, selected, groups):
    """Fix the target to normalized common mass, estimate class means separately."""
    masks = (human, selected)
    means = [response(w,values,m) for m in masks]
    raw = logdiff(*means)
    out = dict(n=[int(m.sum()) for m in masks], raw=float(raw[0]) if np.isfinite(raw[0]) else None,
               raw_interval=bands(raw[1:]))
    used, cells = [], []
    for c in sorted(set(groups)):
        inside = np.array([i==c for i in groups])
        here = [m & inside for m in masks]
        counts = [int(i.sum()) for i in here]
        if min(counts):
            mass = min(i/j for i,j in zip(counts,out["n"],strict=True))
            values_in_cell = [response(w,values,m) for m in here]
            used.append((mass, *values_in_cell))
            cells.append(dict(name=list(c), n=counts, mass=mass,
                              means=[float(x[0]) for x in values_in_cell]))
    total = sum(v[0] for v in used)
    out.update(mass=total, cells=cells)
    if not used:
        return out
    h,g = [sum(x[0]*x[j] for x in used)/total for j in (1,2)]
    adjusted = logdiff(h,g)
    with np.errstate(invalid='ignore'):
        diff = raw-adjusted
    if np.isfinite(adjusted[0]):
        ensure(math.isclose(ratio(*[sum(c["mass"]*c["means"][j] for c in cells)
                                    for j in (0,1)]), adjusted[0], abs_tol=1.e-12), "Bad standardization")
    out.update(adjusted=float(adjusted[0]) if np.isfinite(adjusted[0]) else None,
               interval=bands(adjusted[1:]), composition=bands(diff[1:]),
               composition_point=float(diff[0]) if np.isfinite(diff[0]) else None,
               small=sum(c["mass"] for c in cells if min(c["n"])<5)/total)
    return out

def analyse(rows, seed):
    point = statistics(rows)
    h = [r for r in rows if r["origin"]=="human"]
    g = [r for r in rows if r["origin"]=="generated"]
    alts = sorted(set.intersection(*(set(r["shift_profiles"]) for r in rows)))
    ensure("main" in alts, "Missing primary profile")
    profiles = {k:statistics(rows,k)["delta"] for k in alts}
    ensure(math.isclose(point["delta"],profiles["main"],abs_tol=1.e-12),"Main shift")
    result = dict(primary=point,profiles=profiles,shapes={})
    edges = point["edges"]
    for field in ("domain","size","scenario","model"):
        cells = result["shapes"][field] = {}
        for label in sorted({str(r[field]) for r in rows}):
            if (field=="scenario" and label=="human") or (field=="model" and label=="None"):
                continue
            left = h if field in ("scenario","model") else [r for r in h if str(r[field])==label]
            right = [r for r in g if str(r[field])==label]
            if left and right:
                cells[label] = describe(left,right,edges)
            else:
                cells[label] = dict(one_sided=[len(left),len(right)])
    part = {key:[r["perturbation"] for r in g if r["scenario"]==key and r["perturbation"] is not None]
            for key in PROMPTS}
    ensure(sum(map(len,part.values()))==point["valid_delta"][1] and all(part.values()), "Missing scenario")
    result["contribution"] = centred(point["means"][0],part)
    good = [r for r in rows if r["perturbation"] is not None]
    topics, index = np.unique([str(r["topic_id"]) for r in good],return_inverse=True)
    weights = np.random.default_rng(seed).exponential(size=(REPEATS+1,len(topics)))[:,index]
    weights[0,:] = 1.
    human = np.array([r["origin"]=="human" for r in good])
    scenarios = np.array([r["scenario"] for r in good])
    values = np.array([r["perturbation"] for r in good])
    result.update(valid_topics=len(topics),standard={},seed=seed,
                  weight_sha=hexdigest(weights.astype("<f8").tobytes()))
    for scenario in ("all",*PROMPTS):
        selected = ~human if scenario=="all" else (scenarios==scenario)
        by = result["standard"][scenario] = {}
        for factors in FACTORS:
            groups = [tuple(r[f] for f in factors) for r in good]
            x = by["+".join(factors)] = overlap(values,weights,human,selected,groups)
            expected = point["delta"] if scenario=="all" else result["shapes"]["scenario"][scenario]["delta"]
            ensure(math.isclose(x["raw"],expected,abs_tol=1.e-12), "Raw shift mismatch")
            if len(factors)==2:
                print(scenario,x["n"],"raw/standard/mass/sparse",
                      [None if v is None else round(v,5) for v in
                       (x["raw"],x.get("adjusted"),x["mass"],x.get("small"))],flush=True)
    return result


def run(root, dest):
    for i,selection in enumerate(SIDES):
        meta = external(root,selection)
        for j,lang in enumerate(LANGUAGE):
            rows, info = enriched(root,selection,lang,meta["llmtrace-"+lang])
            print(selection,lang,info["registry"]["coverage"],flush=True)
            out = analyse(rows,SEED+2*i+j)
            out.update(implementation=filehash(Path(__file__)), inputs=info, limits=list(LIMITS),
                       topic_count=len(Counter(str(r["topic_id"]) for r in rows)))
            seal(dest/selection/(lang+".json"),out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root = parser.parse_args().root.resolve(strict=True)
    dest = root/"assessment"/STUDY
    os.umask(0o077)
    with lock(dest/".lock"):
        run(root,dest)
