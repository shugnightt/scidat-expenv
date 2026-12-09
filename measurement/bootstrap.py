"""Stratified paired bootstrap for the three prespecified full-article targets."""
import argparse
import csv
import io
import math
from pathlib import Path

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from pipeline.segment_source import documents, open_parent
from research_reproduction.targets import compare_target
from .statistics import _rank, tts_histogram


ORIGINS = ("human", "generated")
METRICS = ("kl_tts", "delta_shift", "kl_shuffle")
REPEATS = 5000
BOOTSTRAP_SEED = 71203
ALIGNMENTS = 128


def draws_for(pairs, repeats, seed):
    """Keep the original number of pairs in each language and input-length quintile."""
    rng = np.random.default_rng(seed)
    strata = {}
    for i, pair in enumerate(pairs):
        strata.setdefault((pair["lang"], pair["quintile"]), []).append(i)
    counts = np.zeros((repeats, len(pairs)), dtype=np.int32)
    for stratum, indices in sorted(strata.items()):
        group = np.array(indices)
        draws = rng.choice(group, size=(repeats, len(group)), replace=True)
        np.add.at(counts, (np.arange(repeats)[:,None], draws), 1)
    return counts


def make_schedule(documents, maxima, origin, alignments=ALIGNMENTS):
    """Pre-hash each possible (document, copy) once per alignment and class."""
    occurrences = [(i, occ) for i, count in enumerate(maxima) for occ in range(int(count))]
    if len(documents) != len(maxima) or origin not in ORIGINS or any(
            r["lang"] not in ("en","ru") or not 0 <= r["shuffle"] <= 2 for r in documents):
        raise ValueError("Invalid index shuffle schedule")
    keys = [(documents[i]["lang"], documents[i]["source_id"], occ) for i,occ in occurrences]
    selection = {}
    for language in ("en","ru"):
        slots = [j for j,(lang,_,_) in enumerate(keys) if lang==language]
        def select_key(j):
            lang,sid,occ = keys[j]
            return _rank("select",42,lang,origin,sid,occ),sid,occ
        selection[language] = np.asarray(sorted(slots,key=select_key),dtype=np.int32)
    orders = []
    for turn in range(alignments):
        def sort_key(j):
            lang,sid,occ = keys[j]
            return lang,_rank(turn,42,lang,sid,origin,occ),sid,occ
        orders.append(sorted(range(len(keys)),key=sort_key))
    return {"documents":np.array([i for i,_ in occurrences], dtype=np.int32),
            "copies":np.array([occ for _,occ in occurrences], dtype=np.int32),
            "values":np.array([documents[i]["shuffle"] for i,_ in occurrences],dtype=float),
            "selection":selection, "order":np.asarray(orders,dtype=np.int32),
            "maxima":np.asarray(maxima)}


def bootstrap_index(schedules, counts, epsilon=1.e-10):
    """Balance each language in the resample, then filter the preordered occurrence lists."""
    active = {}
    for origin in ORIGINS:
        s = schedules[origin]
        count = np.asarray(counts[origin])
        if count.shape != s["maxima"].shape or np.any(count > s["maxima"]) or np.any(count < 0):
            raise ValueError("Bootstrap counts outside precomputed occurrence schedule")
        active[origin] = count[s["documents"]] > s["copies"]
    for lang in ("en","ru"):
        choices = {}
        for origin in ORIGINS:
            ordered = schedules[origin]["selection"][lang]
            choices[origin] = ordered[active[origin][ordered]]
        size = min(map(len,choices.values()))
        for origin,slots in choices.items():
            active[origin][slots[size:]] = False
    masses = []
    for origin in ORIGINS:
        schedule = schedules[origin]
        mask = active[origin]
        if not schedule["values"][mask].any():
            return None
        orders = schedule["order"]
        selected = orders[mask[orders]].reshape(len(orders), -1)
        mass = schedule["values"][selected] + epsilon
        mass /= mass.sum(axis=1, keepdims=True)
        masses.append(mass)
    p, q = masses
    each = np.sum(p * (np.log(p) - np.log(q)), axis=1)
    return float(np.median(np.maximum(0., each)))


def samples(pairs, edges, alpha, epsilon, *, repeats=REPEATS, alignments=ALIGNMENTS):
    counts = draws_for(pairs, repeats, BOOTSTRAP_SEED)
    metadata = {"draws_sha256": hexdigest(counts.astype("<i4",copy=False).tobytes()),
                "draws_encoding": "C-order little-endian int32 [replicate,pair]; occurrences 0..count-1"}
    if len(pairs) < 2:
        return [dict.fromkeys(METRICS) for _ in range(repeats)], metadata
    schedules = {o:make_schedule([{**p,"shuffle":p[o]["shuffle"]} for p in pairs],
                                 counts.max(axis=0),o,alignments) for o in ORIGINS}
    arrays = {metric: [np.array([p[o][metric] for p in pairs], dtype=float) for o in ORIGINS]
              for metric in ("tts", "perturbation", "shuffle")}
    if any(not np.isfinite(v).all() for by_origin in arrays.values() for v in by_origin):
        raise ValueError("Nonfinite observation in official paired cohort")
    rows = []
    for draw in counts:
        h,g = (np.repeat(v, draw) for v in arrays["tts"])
        hists = tts_histogram(h, g, bins=len(edges)-1, edges=edges, alphas=(alpha,))
        hm,gm = (np.dot(v,draw) / len(pairs) for v in arrays["perturbation"])
        rows.append({"kl_tts":hists["profiles"][0]["value"],
                     "delta_shift": math.log(hm)-math.log(gm) if min(hm,gm)>0 else None,
                     "kl_shuffle": bootstrap_index(schedules, dict.fromkeys(ORIGINS, draw), epsilon)})
    return rows, metadata


def decisions(samples, targets, signatures, point):
    out = {}
    for name in METRICS:
        values = [r[name] for r in samples if r[name] is not None]
        decision = compare_target(targets, name, point[name], signatures[name]["sha256"])
        interval = np.quantile(values,[.025,.975]).tolist() if values else [None,None]
        stable = None
        status = decision["status"]
        if len(values) != len(samples):
            status = "undefined_in_replicates"
        elif decision["passed"] is not None:
            bound = decision["threshold"]
            stable = decision["passed"] and interval[1] <= bound and (name!="delta_shift" or interval[0]>=-bound)
            status = "passed" if stable else "exceeded"
        out[name] = {**decision, "point":point[name], "interval":interval, "n_defined":len(values),
                     "n_missing":len(samples)-len(values), "interval_status":status, "stable_pass":stable}
    return out


def evaluate(parent):
    members = {d["source_id"]: d for d in csv.DictReader(io.StringIO(
        parent.bytes("tables/memberships.csv").decode("utf-8-sig"), newline=""))}
    eligible = documents(parent)
    by_id = {}
    obs = {(r["source_id"],r["origin"]):r for r in parent.json("measurements.json")}
    for doc in eligible:
        sid, origin = doc["source_id"],doc["origin"]
        pair = by_id.setdefault(sid, {"source_id":sid,"lang":doc["lang"],"quintile":int(members[sid]["quintile"])})
        row = obs[sid,origin]
        if row["text_sha256"] != doc["article_sha256"] or row["lang"] != pair["lang"] or row["status"] != "ok":
            raise ValueError("Bootstrap input disagrees with official paired observations")
        pair[origin] = {k:row[k] for k in ("text_sha256","tts","perturbation","shuffle")}
    pairs = [p for _,p in sorted(by_id.items())]
    cond = parent.conditions
    cfg = cond["settings"]["analysis"]
    profiles = cond.get("metric_profiles")
    if not profiles:
        raise ValueError("Bootstrap requires a measured final-profile archive")
    all_scope = parent.json("tables/distributions.json")["ALL"]
    edges = all_scope.get("histogram",{}).get("edges",[])
    summary, = [r for r in parent.json("tables/summary.json") if r["scope"]=="ALL"]
    point = {name:summary[key] for name,key in zip(METRICS,("kltts","delta_shift","klshuffle_index"),strict=True)}
    rows, draws = samples(pairs, edges, cfg["pseudocount"], cfg["shuffle_epsilon"])
    targets = cfg.get("targets")
    checks = decisions(rows, targets, profiles, point)
    statuses = [r["stable_pass"] for r in checks.values()]
    final = False if False in statuses else None if None in statuses else True
    return {"schema":1, "type":"scidat-paired-stratified-bootstrap", "parent":parent.lineage,
            "implementation_sha256":filehash(Path(__file__)), "iterations":len(rows), "rng":"numpy PCG64",
            "numpy":np.__version__, "seed":BOOTSTRAP_SEED, "strata":["lang","input_quintile"],
            "percentiles":[2.5,97.5], "quantile_method":"linear", "frozen_edges":edges,
            "histogram_alpha":cfg["pseudocount"], "shuffle_epsilon":cfg["shuffle_epsilon"],
            "alignments":ALIGNMENTS, "alignment_seed":42, "profile_signatures":profiles,
            "targets_sha256":targets and targets["sha256"], "pairs":pairs, **draws,
            "replicates":rows, "metrics":checks, "stable_pass":final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--run", required=True, type=identifier)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.workspace.resolve()
    run = root / "runs" / args.run
    if args.output.resolve().is_relative_to(run):
        raise ValueError("Bootstrap output must be separate from the verified parent")
    archive = root / "exports" / (args.run + ".zip")
    with open_parent(archive if archive.is_file() else run) as parent:
        if parent.run_id != args.run:
            raise ValueError("Wrong bootstrap parent run")
        result = evaluate(parent)
    output = args.output / "bootstrap.json"
    result["sha256"] = hexdigest(canonical(result))
    with lock(args.output/".bootstrap.lock"):
        if output.exists() and read(output) != result:
            raise ValueError("Output directory already belongs to a different bootstrap calculation")
        save(output, result)
    print(output, result["sha256"])


if __name__ == "__main__":
    main()
