"""Prediction of within-source changes across disjoint writing experiments."""
import argparse
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import BOOTSTRAP_SEED, REPEATS, draws_for
from pipeline.io import filehash, hexdigest, lock, read
from . import cue_transfer as cues
from .paired_grid import members, verify_group
from .replication import CONTROL, FRESH, ensure, seal
from .uncertainty import bands, load

STUDY = "cue-change-v1"
RIDGE = 0.1
FIELDS = sum(cues.GROUPS.values(), ())
TARGETS = ("tts", "log_response")
TEST = {"discovery-44": [42,43,44], "fixed48": [42,45,46,47,48]}


def inputs(root, study):
    path = root/"assessment/cue-transfer-v1"/study/"whole"
    plan, report = read(path/"plan.json"), read(path/"report.json")
    ensure(report["plan"] == filehash(path/"plan.json") and report["data"] == filehash(path/"features.json")
           and plan["code"] == filehash(Path(cues.__file__)), "Feature census mismatch")
    rows = read(path/"features.json")["test"]
    names = plan["names"]
    expected = TEST[study] if study in TEST else [2,38]
    ensure([int(name[4:7]) for name in names] == expected and set(names) == set(rows), "Arm selection")
    parents, roster = members(root, names)
    verify_group(list(rows.values()), parents, "whole", roster["signature"])
    ids = {p["source_id"] for p in parents}
    ensure(parents == plan["test"], "Membership drift")
    for name in names:
        obs, summary = load(root/"assessment"/name/"whole")
        ensure(summary["observations_sha256"] == plan["stamps"][name]["observations"] and
               [{k:v for k,v in r.items() if k != "cues"} for r in rows[name]] ==
               [r for r in obs if r["pair_id"] in ids], "Post-hoc input change")
        ensure(all(set(r["cues"]) == set(FIELDS) for r in rows[name]), "Changed features")
    return parents, {name: rows[name] for name in names}, filehash(path/"report.json"), roster["signature"]


def matrix(parents, rows):
    items = {r["pair_id"]:r for r in rows if r["origin"] == "generated"}
    data = [items[p["source_id"]] for p in parents]
    x = np.asarray([[r["cues"][k] for k in FIELDS] for r in data], dtype=float)
    y = np.asarray([[r["tts"], r["perturbation"]] for r in data], dtype=float)
    for k in ("chars", "words"):
        j = FIELDS.index(k)
        ensure((x[:,j] > 0).all(), "Empty observed document")
        x[:,j] = np.log(x[:,j])
    ensure((y[:,1] > 0).all() and np.isfinite(y).all() and np.isfinite(x).all(), "Incomplete outcome")
    y[:,1] = np.log(y[:,1])
    return x, y


def change(parents, left, right):
    a, b = matrix(parents, left)
    c, d = matrix(parents, right)
    return c-a, d-b


def fit(x, y, keep, penalty=RIDGE):
    """Use one scale and training set for both endpoints. Keep intercept fixed at zero."""
    n = len(x)
    scale = np.sqrt(np.mean(x*x, axis=0))
    good = np.asarray(keep, bool) & (scale > 0)
    z = x[:,good]/scale[good]
    p = z.shape[1]
    result = np.zeros((x.shape[1],y.shape[1]))
    a = z.T@z + (n*penalty)*np.eye(p)
    beta = np.linalg.solve(a, z.T@y)
    design = np.vstack([z, np.sqrt(penalty*n)*np.eye(p)])
    target = np.vstack([y, np.zeros((p,y.shape[1]))])
    ref = np.linalg.lstsq(design, target, rcond=None)[0]
    ensure(np.allclose(beta, ref, rtol=1e-10, atol=1e-12), "Regression ambiguity")
    result[good] = beta/scale[good,None]
    return result


def error(weights, values, centred):
    """Per-column loss, centred separately for every weighted resample and contrast."""
    total = weights.sum(axis=1, keepdims=True)
    raw = (weights@(values**2))/total
    if centred:
        raw = raw - (weights@values/total)**2
    ensure(raw.min() >= -1e-10, "Impossible variance")
    return np.maximum(raw, 0)


def summary(actual, predicted, draws):
    weights = np.vstack((np.ones((1,len(actual))), draws))
    out = {}
    for centred in (False, True):
        base = error(weights, actual, centred).mean(axis=1)
        full = error(weights, actual-predicted["all"], centred).mean(axis=1)
        ensure((base > 0).all(), "Unidentified relative loss")
        performance = {"all":1-full/base}
        for name, preds in predicted.items():
            if name != "all":
                performance[name] = (error(weights, actual-preds, centred).mean(axis=1)-full)/base
        out["centred" if centred else "raw"] = {
            k:dict(point=float(v[0]), interval=bands(v[1:])) for k,v in performance.items()}
    return dict(observed=actual.mean(axis=0).tolist(), predicted=predicted["all"].mean(axis=0).tolist(),
                scores=out)


def study_group(root):
    dest = root/"assessment"/STUDY
    given, old, dig, sig = inputs(root, "replication")
    ensure(list(old) == [CONTROL, FRESH] and len(given) == 256, "Wrong training comparison")
    train_text = {v["text_sha256"] for rows in old.values() for v in rows}
    tests = {k:inputs(root,k) for k in TEST}
    for parents, rows, _, method in tests.values():
        cues.clean_split(given, parents)
        ensure(sig == method and not train_text.intersection(
            r["text_sha256"] for group in rows.values() for r in group), "Training and evaluation overlap")
    plan = dict(implementation=filehash(Path(__file__)), protocol=filehash(Path(__file__).with_suffix(".md")),
                penalty=RIDGE, fields=list(FIELDS), targets=list(TARGETS), seed=BOOTSTRAP_SEED, draws=REPEATS,
                base=dig, comparisons={k:v[2] for k,v in tests.items()}, numpy=np.__version__)
    seal(dest/"plan.json", plan)
    result = dict(plan=filehash(dest/"plan.json"), languages={})
    drop = dict(all=(), **cues.GROUPS)
    print("order", *drop, flush=True)
    for lang in ("ru", "en"):
        train = [p for p in given if p["lang"] == lang]
        x, y = change(train, old[CONTROL], old[FRESH])
        coefficients = {k:fit(x, y, [v not in group for v in FIELDS]) for k, group in drop.items()}
        record = result["languages"][lang] = dict(fits={k:v.tolist() for k,v in coefficients.items()}, tests={})
        for study, (parents, rows, _, _) in tests.items():
            kept = [p for p in parents if p["lang"] == lang]
            weights = draws_for(kept, REPEATS, BOOTSTRAP_SEED)
            digest = hexdigest(weights.astype("<i4").tobytes())
            out = record["tests"][study] = dict(n=len(kept), counts=digest, outcomes={})
            first, *others = list(rows)
            samples = [change(kept, rows[first], rows[o]) for o in others]
            for j, field in enumerate(TARGETS):
                actual = np.column_stack([v[:,j] for _,v in samples])
                pred = {k:np.column_stack([u@beta[:,j] for u,_ in samples]) for k,beta in coefficients.items()}
                targets = out["outcomes"][field] = dict()
                for i, method in enumerate(others):
                    targets[method] = summary(actual[:,[i]], {k:v[:,[i]] for k,v in pred.items()}, weights)
                joint = targets["all"] = summary(actual, pred, weights)
                for key in ("raw","centred"):
                    print(lang, study, field, key,
                          *[round(joint["scores"][key][k]["point"]*100,2) for k in drop], flush=True)
    seal(dest/"report.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base/"assessment"/STUDY/".lock"):
        study_group(base)
