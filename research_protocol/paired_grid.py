"""Compare verified SciDat releases on the same balanced parents and TTS bins.

Preserve each release's native score. For the paired contrast only, pool the
range across both methods and classes, within each format and language scope.
Bootstrap the parent (with all its segments) inside input length x language.
"""
import argparse
from collections import Counter
import math
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import BOOTSTRAP_SEED, ORIGINS, REPEATS, draws_for
from measurement.statistics import tts_histogram
from pipeline.analysis import balance, bin_edges
from pipeline.io import filehash, hexdigest, identifier, lock, read
from .assessment import ensure, statistics
from .independent_primary import same, scalar
from .replication import seal
from .uncertainty import bands, compute, difference, load, persist


def members(root, names):
    groups, roster, signature = [], {}, set()
    for name in names:
        rows, meta = load(root / "assessment" / identifier(name) / "whole")
        pairs = {}
        manifest = root / "lab/runs" / name / "result/input/manifest.json"
        docs = read(manifest)["documents"]
        originals = {r["source_id"]: r for r in docs}
        ensure(len(docs) == len(originals) == len({r["duplicate_group"] for r in docs}),
               "Need one original per duplicate group")
        for r in rows:
            sid = r["pair_id"]
            source = originals[sid]
            identity = (source["lang"], source["sha256"], source["quintile"], source["duplicate_group"])
            ensure((r["lang"], r["quintile"]) == (identity[0], identity[2]) and
                   r["source_id"] == sid and r["origin"] in ORIGINS, "Wrong parent or stratum")
            if r["origin"] == "human":
                ensure(r["text_sha256"] == identity[1], "Different human input")
            ensure(r["origin"] not in pairs.setdefault(sid, {}), "Duplicate side")
            pairs[sid][r["origin"]] = r["text_sha256"]
            signature.add(r["measurement_signature"])
        ensure(all(set(p) == set(ORIGINS) for p in pairs.values()), "Missing side")
        group = {i: {k: originals[i][k] for k in ("lang", "sha256", "quintile", "duplicate_group")}
                 for i in pairs}
        groups.append(group)
        roster[name] = dict(input=filehash(manifest), observations=meta["observations_sha256"],
                            assigned=len(docs), official=len(pairs), identities=pairs)
    ensure(len(signature) == 1, "Different measurement signatures")
    rows = []
    for sid in sorted(set.intersection(*(set(g) for g in groups))):
        ensure(all(g[sid] == groups[0][sid] for g in groups), "Source identity drift")
        rows.append(dict(groups[0][sid], source_id=sid, status="ok",
                         rank_sha256=hexdigest(("scidat.balance.v1:42:" + sid).encode())))
    balance(rows)
    chosen = [r for r in rows if r["status"] == "ok"]
    ensure(chosen and 2*sum(r["lang"] == "ru" for r in chosen) == len(chosen), "No bilingual support")
    return chosen, dict(arms=roster, intersection=rows, signature=signature.pop())


def verify_group(samples, parents, fmt, signature, *, available_delta=False):
    ensure(not available_delta or fmt == "segments", "Only the segment diagnostic allows missing shifts")
    ref = None
    ids = {p["source_id"]: p for p in parents}
    for rows in samples:
        ensure(rows and all(r["lang"] == ids[r["pair_id"]]["lang"] and
                            r["quintile"] == ids[r["pair_id"]]["quintile"] and
                            r["measurement_signature"] == signature for r in rows), "Bad join")
        for r in rows:
            for k in ("tts", "perturbation", "shuffle"):
                if (available_delta and k == "perturbation" and r[k] is None and
                        r["origin"] == "generated" and
                        r["reason"] == "perturbation:no_eligible_dictionary_positions"):
                    continue
                ensure(r.get(k) is not None and math.isfinite(r[k]), "Report partial coverage separately")
        key = lambda r: (r["pair_id"], r["ordinal"], r["origin"])
        ensure(len(rows) == len({key(r) for r in rows}), "Duplicate ordinal")
        h = {key(r): r for r in rows if r["origin"] == "human"}
        if fmt == "whole":
            ensure(Counter(r["pair_id"] for r in rows) == Counter({i: 2 for i in ids}) and
                   len(h) == len(ids), "Lost full pair")
        if ref is None:
            ref = h
        fields = ["text_sha256"]
        if fmt == "whole":
            fields += ["source_id", "tts", "phd", "mle", "perturbation", "shuffle"]
        ensure(ref.keys() == h.keys() and all(h[k][f] == ref[k][f] for k in h for f in fields),
               "Human texts or whole measurements changed")


def grouped_bins(rows, index, cuts):
    sides = []
    for origin in ORIGINS:
        side = [r for r in rows if r["origin"] == origin]
        x = np.asarray([r["tts"] for r in side])
        parent = np.array([index[r["pair_id"]] for r in side])
        ensure(len(x) and np.isfinite(x).all(), "Incomplete TTS side")
        counts = np.zeros((len(index), 12), dtype=np.int64)
        np.add.at(counts, (parent, np.searchsorted(cuts[1:-1], x, side="right")), 1)
        sides.append((x, parent, counts))
    return sides


def asymmetry(left, right):
    def mass(h):
        return (h + 0.5) / (h.sum(axis=1, keepdims=True) + 6)
    p, q = mass(left), mass(right)
    delta = (np.log(p) - np.log(q)) * (p + q)
    return abs(delta.sum(axis=1))


def grid_scores(groups, weights):
    """Same fixed edges. Adaptive sensitivity recalculates shared edges in each draw."""
    limits = []
    for sides in groups:
        for x, parent, counts in sides:
            present = weights[:, parent] > 0
            ensure(present.any(axis=1).all(), "Empty side in a bootstrap draw")
            expanded = np.broadcast_to(x, present.shape)
            limits.append((np.min(expanded, where=present, initial=np.inf, axis=1),
                           np.max(expanded, where=present, initial=-np.inf, axis=1)))
    lo = np.min([x for x, _ in limits], axis=0)
    hi = np.max([x for _, x in limits], axis=0)
    edges = np.linspace(lo, np.where(hi > lo, hi, lo + 1.), 13, axis=1)
    results = []
    for sides in groups:
        fixed = asymmetry(*(weights @ counts for _, _, counts in sides))
        adaptive = []
        for x, parent, _ in sides:
            order = np.argsort(x)
            cum = np.cumsum(weights[:, parent[order]], axis=1)
            totals = np.column_stack((np.zeros(len(cum), dtype=int), cum))
            cells = np.searchsorted(x[order], edges[:, 1:-1], side="left")
            partial = np.take_along_axis(totals, cells, axis=1)
            adaptive.append(np.diff(np.column_stack((totals[:, 0], partial, totals[:, -1])), axis=1))
        results.append((fixed, asymmetry(*adaptive)))
    return edges, results


def paired_shuffle(rows):
    by_id = {o: {r["pair_id"]: r["shuffle"] for r in rows if r["origin"] == o} for o in ORIGINS}
    ids = sorted(by_id["human"])
    ensure(set(ids) == set(by_id["generated"]), "Paired shuffle needs full pairs")
    x, y = [np.array([by_id[o][i] for i in ids]) for o in ORIGINS]
    if min(x.sum(), y.sum()) == 0:
        return None
    p, q = [(z + 1e-10) / math.fsum(z + 1e-10) for z in (x, y)]
    return max(0., math.fsum(p * np.log(p/q)))


def score(root, names, parents, fmt, scope, dest, sig, replay=None, *, available_delta=False):
    if available_delta:
        ensure(replay is None and dest.name.startswith("available-delta-"), "Use a separate diagnostic ID")
    rows, inputs = [], {}
    chosen = [r for r in parents if scope == "ALL" or r["lang"].upper() == scope]
    index = {r["source_id"]: i for i, r in enumerate(chosen)}
    for name in names:
        records, src = load(root / "assessment" / name / fmt)
        rows.append([x for x in records if x["pair_id"] in index])
        inputs[name] = src["observations_sha256"]
    verify_group(rows, chosen, fmt, sig, available_delta=available_delta)
    counts = draws_for(chosen, REPEATS, BOOTSTRAP_SEED)
    summary = dict(names=names, fmt=fmt, scope=scope, parents=list(index), seed=BOOTSTRAP_SEED,
                   repeats=REPEATS, arms={}, changes={}, inputs=inputs, signature=sig,
                   paired_grid_sha256=filehash(Path(__file__)))
    if available_delta:
        summary["missing_perturbation"] = {name:[r["source_id"] for r in group if r["perturbation"] is None]
                                           for name,group in zip(names,rows,strict=True)}
    saved = None
    if replay:
        src = root / "assessment/uncertainty" / identifier(replay) / fmt / scope
        old = read(src / "summary.json")
        ensure(old["fmt"] == fmt and old["scope"] == scope and old["parents"] == list(index)
               and old["names"] == names and old["draws_sha256"] == filehash(src / "draws.npz") and
               old["counts_sha256"] == hexdigest(counts.astype("<i4").tobytes()) and
               all(old["arms"][k]["input_sha256"] == inputs[k] for k in names), "Wrong bootstrap source")
        with np.load(src / "draws.npz", allow_pickle=False) as m:
            ensure(np.array_equal(counts, m["counts"]), "Different parent draws")
            saved = {k: m[k] for k in m.files}
        summary["replay"] = dict(id=replay, summary=filehash(src / "summary.json"))
    cuts = bin_edges([r["tts"] for group in rows for r in group], 12)
    summary["edges"] = cuts.tolist()
    groups = [grouped_bins(side, index, cuts) for side in rows]
    grids, scores = grid_scores(groups, counts)
    arrays = dict(counts=counts)
    before = None
    for j, (name, group, sides, (fixed, flexible)) in enumerate(zip(names, rows, groups, scores, strict=True)):
        links = [index[r["pair_id"]] for r in group]
        if saved is not None:
            point = statistics(group)
            ensure(point == {k: old["arms"][name]["point"][k] for k in point}, "Changed native score")
            samples = {k: saved[f"{j}_{k}"] for k in ("delta", "abs_delta", "kl_shuffle", "wasserstein")}
        else:
            point, samples = compute(group, counts[:, links])
        raw = scalar(group, available_delta=available_delta)
        ensure(all(same(point[k], raw[k]) for k in ("delta", "kl_tts", "kl_shuffle", "wasserstein",
                                                      "forward", "reverse")), "Scalar disagreement")
        x, y = [s[0] for s in sides]
        hist = tts_histogram(x, y, edges=cuts, alphas=(0.5,))
        metric = hist["profiles"][0]
        for it in (0, 1, REPEATS - 1):
            values = [np.repeat(v, counts[it, parent]) for v, parent, _ in sides]
            for bounds, source in ((cuts, fixed), (grids[it], flexible)):
                check = tts_histogram(*values, edges=bounds, alphas=(0.5,))["profiles"][0]["value"]
                ensure(same(check, source[it]), "Grid mismatch")
        samples.update(kl_tts=fixed, adaptive_tts=flexible)
        arrays.update({f"{j}_{key}": values for key, values in samples.items()})
        info = dict(native=point, forward=metric["forward"], reverse=metric["reverse"],
                    kl_tts=metric["value"], jsd=metric["jsd"], w1=hist["wasserstein"],
                    paired_shuffle=paired_shuffle(group) if fmt == "whole" else None,
                    counts=[hist["counts_h"], hist["counts_g"]], auc=raw["auc_greater"],
                    bands={k: bands(v) for k, v in samples.items()})
        summary["arms"][name] = info
        print(fmt, scope, name, len(chosen), point["n"],
              [round(v, 7) for v in (point["kl_tts"], info["kl_tts"], info["forward"], info["reverse"],
                                      info["w1"], point["delta"], point["kl_shuffle"])], flush=True)
        if before is not None:
            prev, old_samples = before
            def changing(s):
                return dict(s, kl_tts=s["adaptive_tts"])
            gap = difference(old_samples, samples)
            adaptive = difference(changing(old_samples), changing(samples))
            summary["changes"][prev + "->" + name] = dict(fixed=gap, adaptive=adaptive)
            print("joint", gap["joint"], adaptive["joint"], "of", gap["defined"], flush=True)
        else:
            before = (name, samples)
    persist(dest / fmt / scope, summary, arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study")
    parser.add_argument("names", nargs="+")
    parser.add_argument("--formats", nargs="+", choices=("whole", "segments"), default=["whole", "segments"])
    parser.add_argument("--replay", help="Existing uncertainty study with identical rows and draws")
    a = parser.parse_args()
    os.umask(0o077)
    root = a.root.resolve(strict=True)
    ensure(len(a.names) == len(set(a.names)) >= 2, "Need distinct arms")
    dest = root / "assessment/paired-grid" / identifier(a.study)
    with lock(dest / ".lock"):
        chosen, spec = members(root, a.names)
        seal(dest / "roster.json", dict(spec, code=filehash(Path(__file__)), replay=a.replay, names=a.names))
        for fmt in a.formats:
            for scope in ("ALL", "RU", "EN"):
                folder = dest / fmt / scope
                if (folder / "summary.json").is_file():
                    prior = read(folder / "summary.json")
                    ensure(prior["draws_sha256"] == filehash(folder / "draws.npz") and
                           all(load(root/"assessment"/k/fmt)[1]["observations_sha256"] == v
                               for k, v in prior["inputs"].items()), "Changed inputs or outputs")
                    continue
                score(root, a.names, chosen, fmt, scope, dest, spec["signature"], a.replay)


if __name__ == "__main__":
    main()
