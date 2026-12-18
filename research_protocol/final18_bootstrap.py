"""Conditional grouped bootstrap of the sealed final18 article comparisons.

No model calls. All members of the same connected source component receive
the same multiplicity, even when they occur in different corpora. Condition
on joint incidence and class counts to keep denominators exactly fixed.
Row 0 is the original sample, never a bootstrap replicate.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from generation.records import digest
from measurement.statistics import _rank, delta_shift, tts_histogram
from pipeline.io import filehash, read
from .assessment import ensure, statistics
from .replication import seal

SEED, REPS = 2026121802, 2000
SIDES = ("human", "generated")
FIELDS = ("kl_tts", "delta", "abs_delta", "kl_shuffle", "forward", "reverse",
          "jsd", "wasserstein", "small_alpha")
LOW = (0, 2, 3)
TURNS = 128
EPS = 1e-10
ROOT = Path(os.environ.get("F", "."))
EXT = ROOT / "final18-external-v1"
SCIDAT = ROOT / "final18-frozen-v1"
STUDY = "final18-grouped-v1"


def columns(point):
    return [point[k] if k != "abs_delta" else abs(point["delta"]) for k in FIELDS]


def family_groups(family):
    """Match native groups and canonical texts transitively. No use of metric values."""
    parent = {}
    aliases = defaultdict(list)

    def root(a):
        parent.setdefault(a, a)
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for slug, rows in family.items():
        seen = set()
        for i, d in enumerate(rows):
            ensure(d["group"] and d["norm"] and d["source_id"], "Missing publication identity")
            ensure(d["norm"] not in seen, "Within-corpus duplicate")
            seen.add(d["norm"])
            a, b = root(("native", d["group"])), root(("text", d["norm"]))
            parent[max(a, b)] = min(a, b)
            aliases[d["norm"]].append((slug, d["lang"], d["origin"]))

    groups = defaultdict(list)
    for slug, rows in family.items():
        for i, d in enumerate(rows):
            key = root(("text", d["norm"]))
            # Roles are a priori sampling quotas in SciDat. No conditioning on
            # language model answers, lengths of outputs or any observed statistic.
            cell = (slug, d["lang"], d["origin"], d.get("quintile", 0), d.get("role", ""))
            groups[key].append((cell, i))
    strata = defaultdict(list)
    cross, exact, conflict = Counter(), Counter(), Counter()
    for key in sorted(groups):
        incidence = tuple(sorted(c for c, i in groups[key]))
        strata[incidence].append(key)
        for link in combinations(sorted({c[0] for c in incidence}), 2):
            cross[link] += 1
    for occ in aliases.values():
        for (u, _, a), (v, _, b) in combinations(sorted(occ), 2):
            exact[u, v] += 1
            if a != b:
                conflict[u, v] += 1
    report = []
    summary = defaultdict(Counter)
    for inc, keys in sorted(strata.items()):
        report.append(dict(cells=[list(t) for t in inc], n=len(keys), identity=digest(keys)))
        for slug, n in Counter(c[0] for c in inc).items():
            summary[slug]["groups"] += len(keys)
            summary[slug]["rows"] += n * len(keys)
            summary[slug]["singleton_stratum_rows"] += n * (len(keys) == 1)
            summary[slug]["small_stratum_rows"] += n * len(keys) * (len(keys) < 10)
    overlaps = [dict(pair=list(k), groups=cross[k], texts=exact[k], conflicts=conflict[k])
                for k in sorted(cross)]
    return groups, strata, dict(strata=report, by_source=dict(summary), overlaps=overlaps)


def counts(family, draws=REPS):
    """One exact n-out-of-n multinomial sample for each joint stratum."""
    groups, strata, info = family_groups(family)
    result = {k: np.zeros((draws + 1, len(v)), dtype=np.int32) for k, v in family.items()}
    for inc, keys in sorted(strata.items()):
        n = len(keys)
        seed = int(digest([SEED, inc, keys]), 16)
        rng = np.random.Generator(np.random.PCG64(seed))
        # Integer selections avoid unequal last-category roundoff in pvals.
        ids = rng.integers(n, size=(draws, n), dtype=np.int64)
        ids += np.arange(draws, dtype=np.int64)[:, None] * n
        mult = np.bincount(ids.ravel(), minlength=draws*n).reshape(draws, n)
        for j, k in enumerate(keys):
            for (slug, *_), i in groups[k]:
                result[slug][0, i] += 1
                result[slug][1:, i] += mult[:, j]
    for slug, grid in result.items():
        ensure(np.all(grid[0] == 1) and np.all(grid.sum(axis=1) == grid.shape[1]),
               "Lost or repeated documents")
        info["by_source"][slug]["counts_sha"] = digest_bytes(grid.astype("<i4", copy=False))
    return result, info


def digest_bytes(array):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


class Alignment:
    """Pre-sort every required (document, occurrence) once, exactly as index_shuffle.

    There is no within-language thinning because every draw is balanced.
    Deleting absent occurrences from each permutation preserves the order of
    the rest. No truncation of digest bits or floating-point sort keys.
    """
    def __init__(self, rows, mult):
        self.lang = rows[0]["lang"]
        side = rows[0]["origin"]
        names = [r["source_id"] for r in rows]
        ensure(len(set(names)) == len(names) and all(
            r["lang"] == self.lang and r["origin"] == side for r in rows), "Bad alignment")
        self.n = len(rows)
        ensure(np.all(mult.sum(axis=1) == self.n), "Variable class size")
        maxima = mult.max(axis=0).tolist()
        pairs = [(i, o) for i, size in enumerate(maxima) for o in range(size)]
        owners, occurrence = np.array(pairs, dtype=np.int32).T
        self.active = mult[:, owners] > occurrence
        self.shifts = np.array([d["shuffle"] for d in rows], dtype=float)[owners] + EPS
        self.logs = np.log(self.shifts)
        self.order = np.empty((TURNS, len(pairs)), dtype=np.int32)
        for t in range(TURNS):
            ranks = [(_rank(t, 42, self.lang, names[i], side, o), names[i], o)
                     for i, o in pairs]
            self.order[t] = sorted(range(len(pairs)), key=ranks.__getitem__)

    def arrange(self, b):
        mask = self.active[b]
        return self.order[mask[self.order]].reshape(TURNS, self.n)


class Language:
    def __init__(self, rows, grid):
        ensure({d["origin"] for d in rows} == set(SIDES), "Missing side")
        self.values = []
        self.mult = []
        self.aligned = []
        for side in SIDES:
            idx = [i for i, d in enumerate(rows) if d["origin"] == side]
            subset = [rows[i] for i in idx]
            part = grid[:, idx]
            values = np.array([[d[k] for k in ("tts", "perturbation", "shuffle")]
                               for d in subset], dtype=np.float64)
            ensure(np.isfinite(values).all() and (values[:, 1:] >= 0).all()
                   and (values[:, 1:] <= 2).all(), "Bad input")
            self.values.append(values)
            self.mult.append(part)
            self.aligned.append(Alignment(subset, part))
        ensure(self.aligned[0].n == self.aligned[1].n, "Unbalanced language")

    def sufficient(self, b):
        h, g = (v.repeat(m[b], axis=0) for v, m in zip(self.values, self.mult, strict=True))
        x, y = self.aligned
        i, j = x.arrange(b), y.arrange(b)
        # Additive across languages before joint normalization in ALL.
        raw = np.sum(x.shifts[i] * (x.logs[i] - y.logs[j]), axis=1)
        return h, g, raw


def summary(h, g, raw):
    histogram = tts_histogram(h[:, 0], g[:, 0])
    a, b = histogram["profiles"]
    delta = delta_shift(h[:, 1].mean(), g[:, 1].mean())[0]
    ensure(delta is not None and h[:, 2].sum() > 0 and g[:, 2].sum() > 0, "Degenerate draw")
    p, q = ((arr[:, 2]+EPS).sum() for arr in (h, g))
    val = np.maximum(0., raw / p + np.log(q) - np.log(p))
    return [a["value"], delta, abs(delta), np.median(val), a["forward"], a["reverse"],
            a["jsd"], histogram["wasserstein"], b["value"]]


def scope(source):
    langs = {d["lang"] for d in source}
    ensure(langs and langs <= {"ru", "en"}, "Invalid language")
    return sorted(langs) + (["all"] if len(langs) == 2 else [])


def replicate(rows, mult, check=(0, 1, 17)):
    scopes = scope(rows)
    work = []
    for lang in scopes:
        if lang == "all":
            continue
        ii = [i for i, d in enumerate(rows) if d["lang"] == lang]
        work.append(Language([rows[i] for i in ii], mult[:, ii]))
    results = {lang: np.empty((len(mult), len(FIELDS))) for lang in scopes}
    for b in range(len(mult)):
        cells = [part.sufficient(b) for part in work]
        if len(cells) == 2:
            a, u = cells
            cells.append((np.vstack((a[0], u[0])), np.vstack((a[1], u[1])), a[2] + u[2]))
        for lang, args in zip(scopes, cells, strict=True):
            result = summary(*args)
            results[lang][b] = result
            if b in check:
                sample = [dict(r, occurrence=o) for r, k in zip(rows, mult[b], strict=True)
                          if lang == "all" or lang == r["lang"] for o in range(k)]
                golden = columns(statistics(sample))
                ensure(np.allclose(golden, result, atol=1e-11, rtol=0),
                       f"Bootstrap differs from reference for {lang} draw {b}")
    return results


def limits(values):
    ensure(values.shape[0] > 1 and np.isfinite(values).all(), "Nonfinite statistics")
    quantiles = np.quantile(values[1:], [.025, .5, .975], axis=0)
    return {f: dict(point=float(p), percentiles=q.tolist())
            for f, p, q in zip(FIELDS, values[0], quantiles.T, strict=True)}


def contrast(all_scores):
    """Single-step one-sided simultaneous lower bounds for gain = other - SciDat."""
    ensure("scidat" in all_scores, "Missing final SciDat data")
    keys, gains = [], []
    for other in sorted(set(all_scores)-{"scidat"}):
        for lang, arr in sorted(all_scores[other].items()):
            keys.append((other, lang))
            gains.append(arr[:, LOW] - all_scores["scidat"][lang][:, LOW])
    a = np.stack(gains, axis=1)
    point, replicates = a[0], a[1:]
    sd = replicates.std(axis=0, ddof=1)
    ensure(np.isfinite(a).all() and np.all(sd > 0), "Cannot studentize a constant comparison")
    maxima = ((replicates - point) / sd).max(axis=(1, 2))
    critical = max(0., float(np.quantile(maxima, .95, method="higher")))
    lower = point - critical * sd
    result = []
    for j, (slug, lang) in enumerate(keys):
        result.append(dict(
            corpus=slug, scope=lang, gains=point[j].tolist(), se=sd[j].tolist(),
            lower=lower[j].tolist(), pct=np.quantile(replicates[:, j], [.025, .975], axis=0).T.tolist(),
            point_win=bool((point[j] > 0).all()), robust_win=bool((lower[j] > 0).all()),
            share=float((replicates[:, j] > 0).all(axis=1).mean())))
    return dict(direction="other_minus_scidat", keys=[FIELDS[j] for j in LOW],
                hypotheses=len(keys)*3, critical=critical, comparisons=result)


def read_family(include_scidat):
    family, signatures, reference = {}, {}, {}
    labels = sorted(EXT.glob("*/*-complete.json"))
    if include_scidat:
        labels += [SCIDAT / (lang + "-complete.json") for lang in ("ru", "en", "all")]
    for path in labels:
        slug = path.parent.name
        if slug in ("llmtrace-ru", "llmtrace-en"):
            slug = "llmtrace"
        elif path.parent == SCIDAT:
            slug = "scidat"
        lang = path.name.split("-")[0]
        record = read(path)
        key = slug + "/" + lang
        ensure(key not in signatures, "Duplicate panel")
        signatures[key] = filehash(path)
        reference[key] = columns(record["metrics"])
        if lang == "all":
            continue
        ensure(record["plan"] == filehash(path.parent / "plan.json"), "Changed roster parent")
        roster = record["roster"]
        ensure(Counter(r["origin"] for r in roster) == {s: 500 for s in SIDES},
               "Not 500 distinct members per class")
        for r in roster:
            v = r["value"]
            ensure(v["usable"] and r["lang"] == lang, "Not a complete language panel")
            row = {k: r[k] for k in ("source_id", "origin", "group", "lang", "norm", "text_sha256")}
            row.update({k: v[k] for k in ("tts", "perturbation", "shuffle")})
            if slug == "scidat":
                row.update(quintile=r["quintile"], role=r["role"])
            family.setdefault(slug, []).append(row)
    ensure(set(signatures) == {s+"/"+k for s, rows in family.items() for k in scope(rows)},
           "An ALL result has not been frozen")
    return family, signatures, reference


def write_array(target, data):
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        np.savez_compressed(handle, **data)
        staged = Path(handle.name)
    ensure(not target.exists(), "Duplicate array")
    staged.replace(target)


def run(include_scidat, output, required=None):
    family, sources, ref = read_family(include_scidat)
    if required:
        ensure(set(required) == set(family), "Missing or unexpected corpus")
    output.mkdir(parents=True, exist_ok=True)
    mult, info = counts(family)
    plan = dict(seed=SEED, repetitions=REPS, fields=list(FIELDS), code=filehash(Path(__file__)),
                sources=sources, design=info)
    seal(output/"plan.json", plan)
    all_scores = {}
    for slug, rows in sorted(family.items()):
        t0 = time.monotonic()
        target = output/(slug+".npz")
        if not target.is_file():
            res = replicate(rows, mult[slug])
            write_array(target, res)
        with np.load(target, allow_pickle=False) as data:
            ensure(set(data.files) == set(scope(rows)), "Lost bootstrap panel")
            scores = {k: data[k] for k in data.files}
        intervals = {}
        for k, observed in scores.items():
            ensure(observed.shape == (REPS+1, len(FIELDS)) and np.allclose(
                   observed[0], ref[slug+"/"+k], atol=1e-10, rtol=0), "Changed point")
            intervals[k] = limits(observed)
        seal(output/(slug+".json"), dict(sha=filehash(target), intervals=intervals))
        all_scores[slug] = scores
        print(slug, len(rows), round(time.monotonic()-t0, 1), "s", flush=True)
    results = contrast(all_scores) if include_scidat else None
    seal(output/"summary.json", dict(plan=filehash(output/"plan.json"), result=results,
         intervals={s: filehash(output/(s+".json")) for s in family}))
    print("verified", len(family), len(sources), flush=True)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inventory", action="store_true")
    cli.add_argument("--require", nargs="+")
    args = cli.parse_args()
    if args.inventory:
        family, _, _ = read_family(False)
        _, _, data = family_groups(family)
        print(data["by_source"], data["overlaps"], flush=True)
    else:
        ensure(args.require and "scidat" in args.require, "Explicit complete family needed")
        run(True, ROOT/STUDY, args.require)


if __name__ == "__main__":
    main()
