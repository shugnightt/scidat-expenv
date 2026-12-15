"""Matched-size long scientific controls, resampling design and attainable length support."""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

from measurement.bootstrap import ORIGINS, REPEATS
from pipeline.analysis import bin_edges
from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read
from . import joint_support as joint
from . import science_measures as science
from . import science_panel
from .assessment import ensure, statistics
from .independent_primary import same
from .priority_whole import IDS, STAGES, PREFIX
from .replication import seal
from .uncertainty import bands, load

VERSION = "domain-support-v1"
LIMITS = ((5, 4), (3, 2), (2, 1))
BASE = "replicate-38-v1"


def paired_tokens(rows, key):
    parts = []
    for side in ORIGINS:
        seq = [(r[key], r["tokens"]) for r in rows if r["origin"] == side]
        ensure(len(seq) == len(dict(seq)), "Repeated parent")
        parts.append(dict(seq))
    ensure(set(parts[0]) == set(parts[1]) and parts[0], "Not a complete pairing")
    return [[d[k] for k in sorted(d)] for d in parts]


def reachable(own, control, paired, ratio):
    """Maximum number of complete parent pairs matchable on both lengths, without reuse."""
    a, b = ratio
    h, g = (np.asarray(x, dtype=np.int64) for x in own)
    x, y = (np.asarray(x, dtype=np.int64) for x in control)
    ensure(a >= b > 0 and len(h) == len(g) and (not paired or len(x) == len(y))
           and all(len(z) and z.min() > 0 for z in (h, g, x, y)), "Invalid lengths")

    def arcs(left, right):
        lower, upper = np.minimum.outer(left, right), np.maximum.outer(left, right)
        return b * upper <= a * lower

    # For paired references, both inequalities must hold for one edge.
    # Otherwise each path uses one H, both sides of one SciDat pair and one G.
    sources, targets = [], []

    def link(i, j):
        sources.extend(i)
        targets.extend(j)

    source = 0
    start = np.arange(1, len(x)+1)
    enter = np.arange(len(h)) + start[-1] + 1
    link(np.zeros_like(start), start)
    if paired:
        u, v = np.nonzero(arcs(x, h) & arcs(y, g))
        link(start[u], enter[v])
        end = enter
    else:
        leave = enter + len(h)
        end = np.arange(len(y)) + leave[-1] + 1
        u, v = np.nonzero(arcs(x, h))
        link(start[u], enter[v])
        link(enter, leave)
        u, v = np.nonzero(arcs(g, y))
        link(leave[u], end[v])
    sink = int(end[-1]) + 1
    link(end, np.full_like(end, sink))
    graph = coo_matrix((np.ones(len(sources), np.int32), (sources, targets)),
                       shape=(sink+1, sink+1)).tocsr()
    return int(maximum_flow(graph, source, sink).flow_value)


def length_support(own, control, paired):
    lhs = paired_tokens(own, "pair_id")
    rhs = paired_tokens(control, "group") if paired else [
        [r["tokens"] for r in control if r["origin"] == side] for side in ORIGINS]
    counts = [reachable(lhs, rhs, paired, r) for r in LIMITS]
    ensure(counts == sorted(counts) and counts[-1] <= min(map(len, [*lhs, *rhs])), "Flow invalid")
    return counts


def selections(rows, size, paired, key, replace, repeats=REPEATS):
    """Share a draw across related FARS papers, use independent keyed streams otherwise."""
    weights = np.zeros((repeats, len(rows)), np.int32)
    seeds = {}
    for side in ORIGINS:
        items = sorted((r["group" if paired else "source_id"], i)
                       for i, r in enumerate(rows) if r["origin"] == side)
        keys = [k for k, _ in items]
        ensure(len(set(keys)) == len(keys) >= size > 0, "Control identity or size")
        idx = np.array([i for _, i in items])
        if not paired or side == "human":
            seed = int(hexdigest(canonical([VERSION, key, side, size, replace]))[:16], 16)
            rng = np.random.default_rng(seed)
            chosen = np.asarray([rng.choice(len(idx), size, replace=replace) for _ in range(repeats)])
            previous = keys
        else:
            ensure(keys == previous, "Missing control partner")
        seeds[side] = seed
        np.add.at(weights, (np.arange(repeats)[:, None], idx[chosen]), 1)
        ensure((weights[:, idx].sum(axis=1) == size).all(), "Bad sample size")
    ensure(replace or weights.max() == 1, "Accidental reuse")
    return seeds, weights


def verify_science(root, lang, plan, tests):
    area = root / "assessment" / science.STUDY
    check = read(area / lang / "verified.json")
    saved = read(area / lang / "point.json")
    summary = root / "assessment/uncertainty" / science.TRIAL / "whole" / lang.upper()
    ensure(check["comparison"] == filehash(summary / "summary.json")
           and science.sha_match(summary, read(summary / "summary.json"))
           and check["report"] == filehash(area / lang / "contrasts.json")
           and read(area / lang / "contrasts.json")["primary"] == filehash(area / lang / "point.json")
           and saved["plan"] == filehash(area / "plan.json") and not saved["counts"],
           "Unverified scientific report")
    blocks = {}
    for kind in STAGES:
        receipt = area / lang / kind / "receipt.json"
        ensure(saved["sources"][kind] == filehash(receipt), "Stage digest")
        for arm in IDS:
            orig = read(root / PREFIX / arm / kind / "receipt.json")
            ensure(plan["stages"][kind] == orig["method"], "Different stage")
        blocks[kind] = science.collect(area, plan, tests, lang, kind)
    rows = []
    for doc, meta, w, s in zip(tests[lang], plan["samples"][lang],
                               blocks["windows"], blocks["shifts"], strict=True):
        key = hexdigest(canonical([science.STUDY, lang, doc["source_id"]]))
        ensure(key == meta["key"] and doc["group"] == meta["group"]
               and doc["sha"] == hexdigest(doc["text"].encode()) == meta["text_sha256"]
               and ORIGINS[doc["label"]] == meta["origin"] and doc["lang"] == lang == meta["lang"]
               and not w["reasons"] and not s["reasons"], "Scientific source identity")
        rows.append(dict(source_id=key, text_sha256=meta["text_sha256"], group=doc["group"],
                         lang=lang, origin=meta["origin"], tokens=w["token_coverage"]["n_tokens"],
                         tts=w["tts"], shuffle=s["shuffle"], perturbation=s["perturbation"]))
    ensure(len({r["source_id"] for r in rows}) == 2*science.N
           and joint.support(rows)[0] == [science.N]*2
           and len({r["group"] for r in rows}) == science.N*(1 if lang == "en" else 2)
           and sum(r["tokens"] for r in rows) == saved["coverage"], "Scientific coverage")
    values = statistics(rows)
    ensure(all(same(values[k], saved["point"][k]) for k in
               ("kl_tts", "delta", "kl_shuffle", "forward", "reverse", "wasserstein")),
           "Scientific point has drifted")
    return rows, filehash(area / lang / "point.json")


def contrast(folder, n, rows, key, paired, inputs, replace):
    seeds, weights = selections(rows, n, paired, key, replace)
    samples, src = joint.checked_samples(folder, rows, weights, dict(input=key, seeds=seeds))
    if not replace:
        for i in (0, REPEATS-1):
            subset = [r for r, k in zip(rows, weights[i], strict=True) if k]
            actual = joint.check_point(subset)
            ensure(all(same(actual[k], samples[k][i]) for k in joint.FIELDS), "Subset drift")
    cuts = np.asarray(bin_edges([r["tts"] for r in rows] +
                                 [r["tts"] for own, *_ in inputs.values() for r in own], 12))
    other = joint.common_kl(rows, weights, cuts)
    methods = {}
    for name, (own, w, point, d, tag) in inputs.items():
        fixed = joint.common_kl(own, np.vstack((np.ones(len(own), dtype=np.int32), w)), cuts)
        scores, _ = joint.evaluate(samples, d, point, other, fixed[1:], float(fixed[0]))
        ensure(all(s["defined"] == REPEATS for s in scores.values()), "Missing contrast")
        methods[name] = dict(values=point, panel_sha256=tag, estimates=scores)
    return dict(seeds=seeds, draws=src, common_edges=cuts.tolist(), methods=methods,
                external_bands={k: bands(v) for k, v in samples.items()})


def existing(root, study):
    old = root / "assessment" / joint.VERSION / study
    registry, plans = {}, {}
    for side in joint.SIDES:
        path = old / side
        plan = read(path / "plan.json")
        report = read(path / "report.json")
        ensure(report["plan"] == filehash(path / "plan.json")
               and plan["registry"] == side and plan["code"] == filehash(Path(joint.__file__))
               and plan["repeats"] == REPEATS and plan["cutoff"] == joint.CUTOFF
               and plan["protocol"] == filehash(Path(joint.__file__).with_name("joint-support.md"))
               and set(report["tracks"]) == set(joint.TRACKS), "Wrong registered comparison")
        registry[side] = report
        plans[side] = plan
    primary, secondary = (plans[s] for s in joint.SIDES)
    ensure(all(primary[k] == secondary[k] for k in ("names", "roster", "n")), "Methods changed")
    for lang in ("ru", "en"):
        for name in primary["names"]:
            p = old / "panel" / lang / identifier(name)
            ensure((p/"draws.npz").is_file() and (p/"summary.json").is_file(), "Missing panel")
    roster, data = joint.panel(root, old, primary["names"])
    n = primary["n"]
    ensure(roster == primary["roster"] and n <= science.N, "Sealed membership or size")
    for lang, table in data.items():
        for name, (own, w, point, _, tag) in table.items():
            ensure(len(own) == 2*n and np.all(w.sum(axis=1) == 2*n), "Unequal size")
            for r in registry.values():
                for x in r["tracks"].values():
                    if x["admitted"] and x["registered"]["language"].lower() == lang:
                        m = x["methods"][name]
                        ensure(m["panel_sha256"] == tag and m["values"] == point, "Drift")
    return registry, data, primary, {k:filehash(old/k/"report.json") for k in registry}


def study_group(root, study):
    base = root / "assessment" / VERSION
    dest = base / study
    registry, data, primary, fingerprint = existing(root, study)
    n = primary["n"]
    folder = root / "assessment" / science.STUDY
    with lock(root/"checks/science-panel.lock"):
        tests = science_panel.panel(root)
    plan = read(folder / "plan.json")
    ensure(plan["panel"] == filehash(root/science_panel.ID/"panel.json")
           and plan["implementation"] == filehash(Path(science.__file__))
           and plan["study"] == science.STUDY, "Scientific protocol or panel changed")
    for side in joint.SIDES:
        ref = root / "assessment" / joint.VERSION / BASE / side / "plan.json"
        ensure(primary["roster"]["signature"] == read(ref)["roster"]["signature"],
               "SciDat measurement method changed")
    manifest = dict(n=n, repeats=REPEATS, names=primary["names"], group=study,
                    code=filehash(Path(__file__)), protocol=filehash(Path(__file__).with_suffix(".md")),
                    science=filehash(folder / "plan.json"), inputs=fingerprint, numpy=np.__version__,
                    ratios=[list(p) for p in LIMITS])
    seal(dest / "plan.json", manifest)
    report = dict(plan=filehash(dest / "plan.json"), science={}, registry={})
    for lang in ("en", "ru"):
        refs, key = verify_science(root, lang, plan, tests)
        paired = lang == "en"
        controls = dict(key=key, point=joint.check_point(refs), tokens=joint.describe_tokens(refs),
                        paired=paired, support={})
        for name, (own, *_) in data[lang].items():
            controls["support"][name] = length_support(own, refs, paired)
        for rep in (False, True):
            mode = "bootstrap" if rep else "subset"
            controls[mode] = contrast(base/"cache"/str(n)/lang/mode, n, refs, key, paired, data[lang], rep)
            for name, m in controls[mode]["methods"].items():
                s = m["estimates"]
                print(lang, name, mode, controls["support"][name],
                      [s[k]["joint"] for k in ("native_conditional", "native_vary_both", "common_vary_both")],
                      flush=True)
        seal(dest / (lang+".json"), controls)
        report["science"][lang] = controls
    for side, doc in registry.items():
        record = {}
        for slug, cfg in sorted(doc["tracks"].items()):
            if not cfg["admitted"]:
                continue
            lang = cfg["registered"]["language"].lower()
            raw, proof = load(root / "assessment" / side / identifier(slug))
            counts, refs = joint.support(raw)
            ensure(proof["observations_sha256"] == cfg["registered"]["reference_sha256"]
                   and len(raw) == 1000 and counts == cfg["coverage"] and min(counts) >= joint.CUTOFF
                   and hexdigest(canonical([r["source_id"] for r in refs])) == cfg["support_sha256"]
                   and cfg["complete"] == joint.check_point(refs), "Control drift")
            entry = dict(coverage=counts, lang=lang, support={})
            for name, (own, *_) in data[lang].items():
                entry["support"][name] = length_support(own, refs, False)
            if study == BASE:
                key = proof["observations_sha256"]
                entry["bootstrap"] = contrast(base/"cache"/str(n)/side/slug, n, refs, key, False,
                                               data[lang], True)
            record[slug] = entry
            print(side, slug, entry["support"], flush=True)
        report["registry"][side] = record
    seal(dest / "report.json", report)
    print("verified", study, n, filehash(dest/"report.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    name = identifier(args.study)
    ensure(name != "cache", "Reserved name")
    os.umask(0o077)
    with lock(root / "assessment" / VERSION / name / ".lock"):
        study_group(root, name)


if __name__ == "__main__":
    main()
