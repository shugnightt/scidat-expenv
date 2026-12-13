"""Decompose held-out LLMTrace ranking without changing any fit, score or document.

Study uses the original balanced 1000-text tests. AUC is partitioned into
all pairs, pairs within the same native type and pairs across types. The
topic bootstrap is the same as in the paired primary test.
"""
import argparse
import math
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.io import filehash, lock, read
from research_reproduction.sampling import stream_jsonl
from .assessment import ensure
from .detector_transfer import WIDTH
from .paired_panel import ARMS, PRIMARY, external
from .measured_panel import NAME
from .paired_outcomes import check_logits, frozen, identity
from .replication import seal
from .transfer_stats import describe, schedule

PROMPTS = ("create", "update", "delete", "expand")
FPRS = (1, 5, 10)
SOURCE = Path(__file__).resolve().parents[1] / "research_reproduction/source-revisions.json"


def attach(root, slug, docs):
    raw = root / "external/sources" / slug / "test.jsonl"
    ref = read(SOURCE)["tracks"][slug]
    ensure(filehash(raw) == ref["test_file_sha256"]["test.jsonl"], "Source changed")
    by_id = {r["source_id"]: i for i, r in enumerate(docs)}
    info = [None] * len(docs)
    for i, item in enumerate(stream_jsonl(raw), 1):
        key = slug + "/test.jsonl:" + str(i)
        if key not in by_id:
            continue
        j = by_id[key]
        doc = docs[j]
        prompt = item["prompt_type"]
        ensure(item["text"] == doc["text"] and str(item["topic_id"]) == doc["group"] and
               item["lang"] == ("eng" if slug.endswith("-en") else "ru") and
               item["label"] == ("ai" if doc["label"] else "human") and
               ((prompt in PROMPTS) if doc["label"] else prompt is None), "Unexpected native row")
        info[j] = (item["data_type"], prompt or "human")
    ensure(all(t and t[0] for t in info), "Missing native metadata")
    return np.array(info).T, ref


def ranking(y, scores, weights, operating=False):
    """Weighted concordance per topic draw with half credit for exact ties."""
    order = np.argsort(-scores, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(scores[order]) != 0])
    labels = y[order]
    result = np.empty((len(weights), 2 + (len(FPRS) if operating else 0)))
    for lo in range(0, len(weights), 128):
        chunk = weights[lo:lo+128, order]
        pos = np.add.reduceat(chunk * labels, starts, axis=1, dtype=np.int32)
        neg = np.add.reduceat(chunk * (1-labels), starts, axis=1, dtype=np.int32)
        cum = neg.cumsum(axis=1)
        n_h = neg.sum(axis=1)
        n_g = pos.sum(axis=1)
        pts = result[lo:lo+len(pos)]
        pts[:, 0] = (pos * (n_h[:, None] - cum + neg * .5)).sum(axis=1)
        pts[:, 1] = n_h * n_g
        if operating:
            ensure(np.all(n_h == 500) and np.all(n_g == 500), "Full ROC base")
            for j, p in enumerate(FPRS):
                pts[:, j+2] = (pos * (cum <= 5*p)).sum(1) / 500
    if len(set(y.tolist())) == 2:
        ensure(math.isclose(roc_auc_score(y, scores), result[0, 0]/result[0, 1],
                            abs_tol=1e-12, rel_tol=0), "Pair count mismatch")
    return result


def estimate(y, scores, weights, domain, prompt, windows):
    full = ranking(y, scores, weights, True)
    entries, support = {}, {}

    def add(name, pair):
        p = pair[:, 1]
        if p[0] == 0:
            support[name] = 0
            return
        support[name] = int(p[0])
        entries[name] = np.divide(pair[:, 0], p, out=np.full_like(p, np.nan), where=p > 0)

    def within(groups, prefix, mask=None, by_group=False):
        if mask is None:
            mask = np.ones(len(y), dtype=bool)
        same = np.zeros_like(full[:, :2])
        for group in np.unique(groups):
            idx = np.flatnonzero(mask & (groups == group))
            if len(idx) == 0:
                continue
            d = ranking(y[idx], scores[idx], weights[:, idx])
            if by_group:
                add("type/" + str(group), d)
            same += d
        total = full[:, :2] if mask.all() else ranking(y[mask], scores[mask], weights[:, mask])
        ensure(np.all(total >= same), "Cell count exceeds total")
        add(prefix+"/within", same)
        add(prefix+"/across", total-same)
        if not mask.all():
            add(prefix+"/all", total)

    add("all", full[:, :2])
    within(domain, "type", by_group=True)
    within(windows, "blocks")
    within(np.char.add(np.char.add(domain, "/"), windows), "type_blocks")
    for p in PROMPTS:
        within(domain, "assignment/" + p, (y == 0) | (prompt == p))
    for j, p in enumerate(FPRS):
        entries["tpr_at_" + str(p) + "pct"] = full[:, j+2]
    ensure(support["all"] == 250000 and sum(support["assignment/"+p+"/all"] for p in PROMPTS) == 250000,
           "Missing assignment")
    return entries, support


def sample_report(root, slug, split, trials, seeds):
    docs = external(root, slug, split["external"][slug])
    (domain, prompt), ref = attach(root, slug, docs)
    y = np.array([r["label"] for r in docs], dtype=np.int32)
    weights, spec = schedule(docs, y, slug)
    summary = dict(source=ref, schedule=spec, by_seed={}, support={}, counts={})
    values = {}
    reference = None
    for (arm, seed), (folder, plan, rec) in trials.items():
        src = read(folder / (slug+".json"))
        ensure(identity(src["records"]) == identity(docs), "Changed test")
        if reference is None:
            reference = src["records"]
        ensure(reference == src["records"], "Texts or lengths differ")
        windows = np.array(["multiple" if r["length"] > WIDTH else "single" for r in reference])
        primary = src["predictions"]["whole"]
        scores = check_logits(primary, y, rec["cut"])
        obs, n = estimate(y, scores, weights, domain, prompt, windows)
        ensure(not summary["support"] or summary["support"] == n, "Unpaired comparisons")
        summary["support"] = n
        ensure(abs(obs["all"][0] - primary["auroc"]) < 1e-12, "Primary discrepancy")
        counts = {}
        for tag, cutoff in (("zero", 0), ("validation", rec["cut"])):
            cm = np.bincount(y * 2 + (scores >= cutoff), minlength=4)
            tn, fp, fn, tp = cm
            f = tp/(2*tp+fn+fp) + tn/(2*tn+fn+fp)
            expected = primary["macro_f1" if tag == "zero" else "macro_f1_at_validation_cut"]
            ensure(abs(f-expected) < 1e-12, "Confusion matrix mismatch")
            counts[tag] = dict(tn_fp_fn_tp=cm.tolist(), macro_f1=f)
        summary["by_seed"][folder.name] = dict(verification=rec["receipts"], thresholds=counts)
        values[arm, seed] = obs
    for tag, arr in (("type", domain), ("assignment", prompt), ("blocks", windows)):
        summary["counts"][tag] = {str(k): np.bincount(y[arr == k], minlength=2).tolist() for k in np.unique(arr)}
    result = {}
    for key in values["v2", seeds[0]]:
        x = {arm:np.stack([values[arm, s][key] for s in seeds]) for arm in ARMS}
        x["change"] = x["v38"] - x["v2"]
        result[key] = {k:dict(points=v[:, 0].tolist(), mean=describe(v.mean(0))) for k, v in x.items()}
        if key in ("all", "type/within", "type/across", "type_blocks/within",
                   "assignment/create/within", "tpr_at_5pct"):
            print(slug, key, n.get(key, "ROC"), [round(v[:, 0].mean(), 5) for v in x.values()],
                  "95%", np.round(result[key]["change"]["mean"]["q"][::2], 5).tolist(), flush=True)
    summary["estimates"] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("initial", "both", "verified"))
    arg = parser.parse_args()
    root = arg.root.resolve(strict=True)
    os.umask(0o077)
    base = root / NAME
    reg = base / "split.json"
    split = read(reg)
    out = base / "trace-decomposition-v1"
    with lock(out / ".lock"):
        seeds = split["seeds"][:1 if arg.phase == "initial" else 2]
        ensure(len(split["seeds"]) == 2, "Unregistered starts")
        report = dict(seeds=seeds, code=filehash(Path(__file__)), phase=arg.phase,
                      registration=filehash(reg), tracks={})
        if arg.phase == "verified":
            evidence = read(base / "outcomes-final.json")
            ensure(evidence["split"] == report["registration"] and
                   evidence["archive_check"] == filehash(base / "archive-check.json"), "Final validation")
            report["archive_check"] = evidence["archive_check"]
        fits = {(arm, seed):frozen(root, arm, seed, False) for arm in ARMS for seed in seeds}
        for slug in PRIMARY:
            report["tracks"][slug] = sample_report(root, slug, split, fits, seeds)
        seal(out / (arg.phase + ".json"), report)


if __name__ == "__main__":
    main()
