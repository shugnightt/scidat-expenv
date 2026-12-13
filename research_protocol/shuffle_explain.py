"""Diagnostic decomposition of the registered shuffle index. No edits to primary scores.

Condition on all observed distances and on the official selection within language.
E[KL] = KL(P_lang || Q_lang) + sum_l P_l [KL(p_l || U_l) + KL(U_l || q_l)].
Here p and q are the normalized observed H and G distances, respectively.
The published project statistic is a median of 128 orders, not this expectation.
Report their difference explicitly and leave the official statistic unchanged.
"""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path

import numpy as np
from measurement.bootstrap import BOOTSTRAP_SEED, REPEATS, draws_for
from measurement.statistics import index_shuffle
from pipeline.io import filehash, lock, read

from .assessment import ensure
from .compare_registry import TRACKS
from .priority_whole import IDS
from .replication import PILOT, REFERENCE, seal
from .shift_context import STUDY, prepare
from .uncertainty import bands, load, population

EPSILON = 1e-10
ORIGINS = ("human", "generated")
FIELDS = ("language", "human", "generated", "expected", "order_residual", "official")


def exact(rows):
    idx = index_shuffle(rows, epsilon=EPSILON)
    ensure(idx["value"] is not None, "Undefined shuffle")
    chosen = {(v["source_id"], v["origin"]) for v in idx["members"]}
    docs = [r for r in rows if (r["source_id"], r["origin"]) in chosen]
    ensure(len(docs) == len(chosen) == 2*idx["n_h"], "Membership")
    sums = {o: math.fsum(r["shuffle"] + EPSILON for r in docs if r["origin"] == o) for o in ORIGINS}
    pieces = {}
    detail = defaultdict(float)
    var = 0.0
    for lang in sorted({r["lang"] for r in docs}):
        local = [r for r in docs if r["lang"] == lang]
        h, g = ([r for r in local if r["origin"] == o] for o in ORIGINS)
        x, y = (np.array([r["shuffle"] for r in part], dtype=float) + EPSILON for part in (h, g))
        n = len(x)
        ensure(n == len(y) and n > 0, "Conditional sizes")
        a, b = x.sum()/sums["human"], y.sum()/sums["generated"]
        p, q = x/x.sum(), y/y.sum()
        # Convex remainders give nonnegative, additive document contributions.
        hp = (n*p*np.log(n*p) - n*p + 1)/n
        gq = (n*q - 1 - np.log(n*q))/n
        cross = float(a*math.log(a/b))
        vh, vg = float(a*hp.sum()), float(a*gq.sum())
        ensure(abs(vg - a*(math.log(y.mean()) - np.log(y).mean())) < 1e-12, "AM/GM check")
        v = float(a*a*np.sum((p - 1/n)**2)*np.sum((np.log(q)-np.log(q).mean())**2)/(n-1)) if n > 1 else 0.
        var += v
        # Independently sum every possible H/G position match in this language.
        if n <= 1300:
            all_pairs = np.sum(a*p[:, None] * np.log((a*p[:, None])/(b*q[None, :]))) / n
            ensure(abs(float(all_pairs) - cross - vh - vg) < 1e-11, "Pair sum disagrees")
        for r, value in zip(g, gq, strict=True):
            detail[str(r.get("quintile", "unknown"))] += float(a*value)
        largest = np.argsort(-gq, kind="stable")[:5]
        pieces[lang] = dict(n=n, masses=[float(a), float(b)], language=cross,
                            human=vh, generated=vg, generated_raw_mean=float(y.mean()-EPSILON),
                            generated_zeros=int((y == EPSILON).sum()),
                            human_zeros=int((x == EPSILON).sum()),
                            generated_quartiles=np.quantile(y-EPSILON, [.025,.25,.5,.75,.975]).tolist(),
                            largest=[dict(source=g[i]["source_id"], value=g[i]["shuffle"],
                                          contribution=float(a*gq[i]), quintile=g[i].get("quintile"))
                                     for i in largest])
    comp = {k:math.fsum(t[k] for t in pieces.values()) for k in FIELDS[:3]}
    expected = math.fsum(comp.values())
    ensure(abs(sum(detail.values()) - comp["generated"]) < 1e-12, "Contribution check")
    empirical = np.asarray([v["value"] for v in idx["alignments"]])
    ensure(len(empirical) == 128 and float(np.median(empirical)) == idx["value"], "Official order statistic")
    return dict(**comp, n=idx["n_h"], expected=expected, official=idx["value"],
                order_residual=idx["value"]-expected, mean_128=float(empirical.mean()),
                uniform_order_sd=math.sqrt(var), empirical_sd=float(empirical.std()),
                by_language=pieces, by_source_quintile=dict(detail))


def draw_expected(rows, ids, w):
    by_key = {(r["source_id"], r["origin"]): r for r in rows}
    h, g = ([by_key[i, o] for i in ids] for o in ORIGINS)
    ensure(len(by_key) == len(rows) == len(ids)*2 and all(r["shuffle"] is not None for r in rows),
           "Use complete whole documents only")
    x, y = (np.array([r["shuffle"] + EPSILON for r in seq]) for seq in (h,g))
    language = np.array([r["lang"] for r in h])
    total_x, total_y = w@x, w@y
    hpart = w@(x*np.log(x))/total_x
    cross_entropy = np.zeros(len(w))
    for label in sorted(set(language)):
        m = language == label
        cross_entropy += (w[:,m]@x[m]) * (w[:,m]@np.log(y[m])) / w[:,m].sum(axis=1)
    return hpart - np.log(total_x) - cross_entropy/total_x + np.log(total_y)


def compare(left, right, stage, scope):
    a, b = [exact(v) for v in (left,right)]
    change = {k:b[k]-a[k] for k in FIELDS}
    ensure(abs(sum(change[k] for k in ("language","human","generated","order_residual")) -
               change["official"]) < 1e-12, "Attribution")
    report = dict(old=a, new=b, new_minus_old=change)
    if "segments" not in stage:
        h = [[r for r in group if r["origin"] == "human"] for group in (left, right)]
        identity = lambda rs: sorted((r["source_id"], r["text_sha256"], r["shuffle"]) for r in rs)
        ensure(identity(h[0]) == identity(h[1]) and abs(change["human"]) < 1e-12, "Changed H")
        sources = sorted(h[0], key=lambda r:r["source_id"])
        ids = [r["source_id"] for r in sources]
        w = draws_for(sources, REPEATS, BOOTSTRAP_SEED)
        weights = np.vstack((np.ones((1,len(ids)), dtype=np.int32), w))
        u, v = [draw_expected(rows, ids, weights) for rows in (left, right)]
        ensure(abs(u[0]-a["expected"]) < 1e-12 and abs(v[0]-b["expected"]) < 1e-12, "Draw check")
        report.update(expected_diff=bands((v-u)[1:]), expected_decrease=int((v[1:] < u[1:]).sum()))
    print(stage, scope, "H/G counts", a["n"], b["n"], "change", [round(change[k],7) for k in FIELDS],
          "expectation band", report.get("expected_diff",{}).get("q",[]), flush=True)
    return report


def evaluate(root, stage):
    if stage == "preview":
        src = root / STUDY / "preview.json"
        ref = read(src)
        raw, roles, ids, provenance = prepare(root)
        ensure(ref["sources"] == provenance and ref["scopes"]["ALL"]["parents"] == ids, "Stale E5 inventory")
        arms = [[dict(raw[name if o == "generated" else IDS[0]][i, o], quintile=roles[i]["quintile"])
                 for i in ids for o in ORIGINS] for name in IDS]
        inputs = [filehash(src)]
    else:
        names = (REFERENCE, PILOT) if stage.startswith("pilot") else IDS
        fmt = "segments" if stage.endswith("segments") else "whole"
        ids = sorted(set.intersection(*(set(population(root,name)) for name in names)))
        data = [load(root / "assessment" / name / fmt) for name in names]
        inputs = [info["observations_sha256"] for _, info in data]
        arms = [[r for r in rows if r["pair_id"] in ids] for rows, _ in data]
    result = {}
    for scope in ("ALL","RU","EN"):
        groups = [[r for r in rows if scope == "ALL" or r["lang"].upper() == scope] for rows in arms]
        res = compare(*groups, stage, scope)
        if stage == "preview":
            for arm, name in zip(("old", "new"), IDS):
                ensure(abs(ref["scopes"][scope]["estimates"][name]["kl_shuffle"] -
                           res[arm]["official"]) < 1e-12, "Preview differs")
        result[scope] = res
    return dict(inputs=inputs, parents=ids, scopes=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("preview","pilot","pilot-segments","whole","segments","external","redraw"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    dest = root / "assessment/shuffle-explanation-v1"
    with lock(dest / (args.stage + ".lock")):
        code = filehash(Path(__file__))
        if args.stage in ("external", "redraw"):
            for name in TRACKS:
                folder = root / "assessment" / args.stage / name
                if not any((folder/f).is_file() for f in ("primary.json","summary.json")):
                    continue
                rows, source = load(folder)
                path = dest / args.stage / (name+".json")
                if path.exists():
                    stored = read(path)
                    ensure(stored["input"] == source["observations_sha256"] and stored["code"] == code,
                           "External provenance changed")
                    continue
                info = exact(rows)
                ensure(abs(info["official"]-source["metrics"]["ALL"]["kl_shuffle"]) < 1e-12,
                       "External estimate differs")
                seal(path,dict(summary=info, input=source["observations_sha256"], code=code))
                print(args.stage,name,info["official"],info["expected"],flush=True)
        else:
            report = evaluate(root,args.stage)
            if args.stage == "whole":
                prior = read(dest/"preview.json")
                ensure(prior["code"] == code and prior["parents"] == report["parents"], "Sample differs")
                for group in report["scopes"]:
                    for k in FIELDS:
                        for label in ("new", "old"):
                            ensure(abs(prior["scopes"][group][label][k] -
                                       report["scopes"][group][label][k]) < 1e-12, "Archive mismatch")
            seal(dest/(args.stage+".json"),dict(**report,code=code))


if __name__ == "__main__":
    main()
