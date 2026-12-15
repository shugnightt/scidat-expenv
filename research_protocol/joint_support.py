"""Audit the measured registry and compare equal-size same-language complete cases.

The full-protocol record and simultaneous support have different denominators.
No benchmark document is paired with an arbitrary counterpart.
"""
import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import ORIGINS, BOOTSTRAP_SEED, REPEATS, draws_for
from measurement.statistics import tts_histogram
from pipeline.analysis import bin_edges
from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read
from research_reproduction.sampling import checked_manifest
from .assessment import ensure, statistics
from .benchmark_audit import check_summary, verified_observations, eligibility
from .compare_registry import TRACKS, external
from .independent_primary import scalar, same
from .paired_grid import members, verify_group, asymmetry
from .replication import seal
from .uncertainty import load, compute, difference, persist, bands

VERSION = "joint-support-v1"
SIDES = ("external", "redraw")
FIELDS = ("kl_tts", "abs_delta", "kl_shuffle", "wasserstein", "delta")
RAW = ("tts", "shuffle", "perturbation")
CUTOFF = 400


def support(rows):
    groups = {o: [] for o in ORIGINS}
    for r in rows:
        ensure(r["origin"] in groups, "Invalid class")
        if all(r.get(k) is not None and np.isfinite(r[k]) for k in RAW):
            groups[r["origin"]].append(r)
    return [len(groups[o]) for o in ORIGINS], sum((sorted(groups[o], key=lambda r:r["source_id"])
                                                  for o in ORIGINS), [])


def describe_tokens(rows):
    return {o: np.quantile([r["tokens"] for r in rows if r["origin"] == o],
                            [.1, .5, .9]).tolist() for o in ORIGINS}


def view(stats):
    return {k: (abs(stats["delta"]) if k == "abs_delta" else stats[k])
            for k in (*FIELDS, "forward", "reverse")}


def check_point(rows):
    stats = statistics(rows)
    check = scalar(rows)
    ensure(all(same(stats[k], check[k]) for k in
               ("kl_tts", "delta", "kl_shuffle", "forward", "reverse", "wasserstein")), "Point mismatch")
    return view(stats)


def reconcile(root, which, slug, meta):
    folder = root/"assessment"/which/slug
    compact, prior = load(folder)
    ensure(prior["observations_sha256"] == meta["reference_sha256"] and prior["dataset"] == slug,
           "External identity")
    source = root/"external/runs"/identifier(prior["source"])
    manifest = checked_manifest(source/"datasets"/slug)
    current = read(source/"measurement-status.json")[slug]
    original = read(source/"summary.json")["datasets"][slug]
    ensure(original["status"] == "measured" and not current["errors"] and
           original["observation_sha256"] == current["shards"] and
           manifest["manifest_sha256"] == original["manifest_sha256"] == prior["manifest_sha256"]
           and manifest["sample_sha256"] == prior["sample_sha256"] and
           filehash(source/"config.json") == prior["config_sha256"] and
           filehash(source/"code.json") == prior["code_sha256"], "Stale external registration")
    raw = verified_observations(source/"datasets"/slug, manifest, current)
    ensure(len(raw) == 1000 == len({x["text_sha256"] for x in raw}) and raw == compact,
           "Saved observations differ from measured shards")
    ensure({x["measurement_signature"] for x in raw} == {meta["signature"]} and
           {x["lang"].upper() for x in raw} == {meta["language"]} and
           Counter(x["origin"] for x in raw) == {"human":500,"generated":500}, "Class or method drift")
    stats = statistics(raw)
    ensure(check_summary(source, slug, {"ALL":stats}) and stats == prior["metrics"]["ALL"],
           "Official metric mismatch")
    criteria = eligibility(raw, manifest["statistics"], current, stats)
    ensure({k:v["reason"] for k,v in criteria.items() if v["reason"]} == meta["excluded"],
           "Changed coverage rule")
    counts, complete = support(raw)
    info = dict(registered=meta, source=filehash(source/"summary.json"), recalculated=view(stats),
                sample=manifest["sample_sha256"], coverage=counts, groups=prior["groups"],
                selected_tokens=describe_tokens(raw), admitted=not meta["excluded"] and min(counts)>=CUTOFF,
                support_sha256=hexdigest(canonical([r["source_id"] for r in complete])))
    if info["admitted"]:
        info.update(complete=check_point(complete), complete_tokens=describe_tokens(complete))
    if which == "redraw":
        frozen = read(source/"draw.json")
        ensure(frozen["second"] == prior["manifest_sha256"] and frozen["sample_sha256"] == info["sample"],
               "Wrong external redraw")
        info.update(overlap=frozen["overlap"], changed_ids=frozen["changed_ids"])
    return info, complete


def selection_weights(rows, sample_hash, size, repeats):
    """Fixed order within class, keyed independent streams and no replacement."""
    weights = np.zeros((repeats, len(rows)), dtype=np.uint8)
    seeds = {}
    for o in ORIGINS:
        seed = int(hexdigest(canonical([VERSION, sample_hash, o, size]))[:16], 16)
        seeds[o] = seed
        rng = np.random.default_rng(seed)
        idx = np.array([i for i,r in enumerate(rows) if r["origin"] == o], dtype=int)
        ensure(len(idx)>=size>0, "Insufficient support")
        for j in range(repeats):
            weights[j, rng.choice(idx, size=size, replace=False)] = 1
        ensure(np.all(weights[:,idx].sum(axis=1) == size), "Incomplete draw")
    return seeds, weights


def common_kl(rows, weights, edges):
    """Re-bin on the complete fixed range in both datasets, independent of order."""
    counts = []
    for side in ORIGINS:
        ids = [i for i,r in enumerate(rows) if r["origin"]==side]
        x = [rows[i]["tts"] for i in ids]
        ensure(min(x)>=edges[0] and max(x)<=edges[-1], "Uncovered observation")
        bins = np.searchsorted(edges[1:-1], x, side="right")
        counts.append(np.column_stack([weights[:, np.asarray(ids)[bins==j]].sum(axis=1) for j in range(12)]))
    values = asymmetry(*counts)
    for j in (0, len(weights)-1):
        inputs = [[t["tts"] for i,t in enumerate(rows) if t["origin"]==o for _ in range(weights[j,i])]
                  for o in ORIGINS]
        ref = tts_histogram(*inputs, edges=edges)["profiles"][0]["value"]
        ensure(same(ref, values[j]), "Common-grid mismatch")
    return values


def checked_samples(folder, rows, weights, provenance):
    """One cache per unique cohort, seed and weight stream. Verify reuse against its exact inputs."""
    stamp = dict(code=filehash(Path(__file__)), inputs=provenance,
                 keys=hexdigest(canonical([[r[k] for k in ("source_id","origin","text_sha256",*RAW)]
                                            for r in rows])),
                 weights=hexdigest(weights.astype("<i4").tobytes()), repeats=len(weights))
    with lock(folder/".lock"):
        if (folder/"summary.json").is_file():
            saved = read(folder/"summary.json")
            ensure(saved["stamp"] == stamp and saved["draws_sha256"] == filehash(folder/"draws.npz"),
                   "Stale reusable draws")
            with np.load(folder/"draws.npz", allow_pickle=False) as data:
                arrays = {k:data[k] for k in data.files}
        else:
            point, d = compute(rows, weights)
            arrays = {k:d["adaptive_tts" if k=="kl_tts" else k] for k in FIELDS}
            point = view(point)
            persist(folder, dict(stamp=stamp, point=point), arrays)
        ensure(set(arrays)==set(FIELDS) and all(x.shape == (len(weights),) for x in arrays.values()),
               "Invalid saved distribution")
    return arrays, filehash(folder/"summary.json")


def reference_sample(dest, rows, info, n):
    seeds, weights = selection_weights(rows, info["sample"], n, REPEATS)
    samples, key = checked_samples(dest, rows, weights, dict(input=info["support_sha256"], seeds=seeds))
    for j in (0, REPEATS-1):
        subset = [r for r,k in zip(rows, weights[j], strict=True) if k]
        ref = check_point(subset)
        ensure(all(same(ref[k], samples[k][j]) for k in FIELDS), "Independent draw disagrees")
        if j==0:
            first = dict(point=ref, ids=[r["source_id"] for r in subset], tokens=describe_tokens(subset))
    info.update(draws=key, seeds=seeds, first=first, n=n, external_bands={k:bands(v) for k,v in samples.items()})
    return weights, samples

def panel(root, dest, names):
    parents, roster = members(root, names)
    full = {}
    for name in names:
        rows, saved = load(root/"assessment"/name/"whole")
        ensure(saved["observations_sha256"] == roster["arms"][name]["observations"], "Panel changed")
        full[name] = rows
    out = {}
    for lang in ("ru", "en"):
        group = [p for p in parents if p["lang"] == lang]
        index = {p["source_id"]:i for i,p in enumerate(group)}
        draws = draws_for(group, REPEATS, BOOTSTRAP_SEED)
        cells = [[r for r in full[name] if r["pair_id"] in index] for name in names]
        verify_group(cells, group, "whole", roster["signature"])
        out[lang] = {}
        for name, rows in zip(names, cells, strict=True):
            weights = draws[:,[index[r["pair_id"]] for r in rows]]
            point = check_point(rows)
            samples, key = checked_samples(dest/"panel"/lang/name, rows, weights,
                                           dict(input=roster["arms"][name]["observations"], seed=BOOTSTRAP_SEED))
            out[lang][name] = rows, weights, point, samples, key
            print("panel", lang, name, len(group), [round(point[k],5) for k in FIELDS], flush=True)
    return roster, out


def evaluate(theirs, ours, point, common_theirs, common_ours, common_point):
    summary, votes = {}, {}
    for grid in ("native", "common"):
        a = dict(theirs, kl_tts=common_theirs) if grid=="common" else theirs
        b = dict(ours, kl_tts=common_ours) if grid=="common" else ours
        own = {k:point[k] for k in FIELDS}
        if grid=="common":
            own["kl_tts"] = common_point
        for label, method in (("conditional",own), ("vary_both",b)):
            key = grid+"_"+label
            result = difference(a, method)
            d = np.column_stack([a[k]-method[k] for k in FIELDS[:3]])
            win = np.isfinite(d).all(axis=1) & (d>0).all(axis=1)
            ensure(int(win.sum()) == result["joint"], "Strict win count")
            summary[key] = result
            votes[key] = win
            if label == "conditional":
                result["first_gaps"] = [float(a[k][0]-own[k]) for k in FIELDS]
                result["first_win"] = bool(win[0])
    return summary, votes


def historical(root, names, records):
    result = {}
    for name in names:
        rows, meta = load(root/"assessment"/name/"whole")
        result[name] = {}
        for scope in ("ALL","RU","EN"):
            group = [r for r in rows if scope=="ALL" or r["lang"].upper()==scope]
            point = check_point(group)
            ensure(all(same(point[k], meta["metrics"][scope][k]) for k in
                       ("kl_tts","delta","kl_shuffle","wasserstein")), "Autonomous point mismatch")
            table = {}
            for slug, info in records.items():
                ref = info["registered"]
                if scope not in ("ALL", ref["language"]):
                    continue
                gap = [info["recalculated"][k]-point[k] for k in FIELDS]
                table[slug] = dict(gaps=gap, joint=all(x>0 for x in gap[:3]), eligible=not ref["excluded"])
            result[name][scope] = dict(n=len(group)//2, point=point, tracks=table)
    return result


def compare(root, names, dest, which):
    base = root/"assessment"/VERSION
    roster, data = panel(root, dest, names)
    seed = 42 if which=="external" else 20261213
    n = sum(p["status"]=="ok" for p in roster["intersection"])//2
    ensure(0<n<=CUTOFF, "Outside preregistered matched-size range")
    spec = dict(registry=which, seed=seed, n=n, names=names, repeats=REPEATS, roster=roster,
                code=filehash(Path(__file__)), protocol=filehash(Path(__file__).with_name("joint-support.md")),
                numpy=np.__version__, cutoff=CUTOFF)
    seal(dest/which/"plan.json", spec)
    measures = external(root, which)
    ensure(set(measures)==set(TRACKS), "Incomplete registered set")
    records, aligned = {}, {name:{} for name in names}
    for slug in TRACKS:
        ref = measures[slug]
        ensure(ref["signature"] == roster["signature"], "Different protocol")
        info, rows = reconcile(root, which, slug, ref)
        records[slug] = info
        print("checked", which, slug, ref["language"], info["coverage"], info["admitted"], flush=True)
        if not info["admitted"]:
            continue
        weights, samples = reference_sample(base/"cache"/which/str(n)/slug, rows, info, n)
        lang = ref["language"].lower()
        x = [r["tts"] for r in rows]+[r["tts"] for name in names for r in data[lang][name][0]]
        cuts = np.array(bin_edges(x,12))
        external_fixed = common_kl(rows, weights, cuts)
        info.update(common_edges=cuts.tolist(), methods={})
        for name in names:
            own, w, point, d, src = data[lang][name]
            common = common_kl(own, np.vstack((np.ones(len(own),dtype=np.int32), w)), cuts)
            scores, votes = evaluate(samples, d, point, external_fixed, common[1:], float(common[0]))
            info["methods"][name] = dict(values=point, common_grid_kl=float(common[0]),
                                        tokens=describe_tokens(own), panel_sha256=src, estimates=scores)
            aligned[name][slug] = votes
            print(name, "reference minus method", [round(x,4) for x in scores["native_conditional"]["first_gaps"]],
                  "joint", [s["joint"] for s in scores.values()], flush=True)
    overall = {}
    for name, pairs in aligned.items():
        ensure(pairs, "Empty comparison")
        aggregate = {}
        for key in next(iter(pairs.values())):
            count = np.sum([group[key] for group in pairs.values()], axis=0)
            aggregate[key] = dict(n_tracks=len(pairs), distribution=np.bincount(count,minlength=len(pairs)+1).tolist(),
                                  mean=float(np.mean(count)), count_bands=bands(count), first=int(count[0]))
        overall[name] = aggregate
        print(which, name, {k:round(s["mean"],3) for k,s in aggregate.items()}, flush=True)
    receipt = dict(plan=filehash(dest/which/"plan.json"), tracks=records, aggregate=overall,
                   autonomous=historical(root,names,records))
    seal(dest/which/"report.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study")
    parser.add_argument("names", nargs="+")
    parser.add_argument("--selection", choices=SIDES, nargs="+", default=SIDES)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    study = identifier(args.study)
    ensure(study != "cache" and len(args.names) == len(set(args.names)), "Invalid study")
    dest = root/"assessment"/VERSION/study
    with lock(dest/".lock"):
        for which in args.selection:
            compare(root, args.names, dest, which)


if __name__ == "__main__":
    main()
