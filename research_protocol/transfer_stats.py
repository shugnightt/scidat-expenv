"""Conditional test uncertainty for frozen mDeBERTa predictions, paired by LLMTrace topic."""
import argparse
from collections import defaultdict
from pathlib import Path
import math
import os

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from .assessment import ensure
from .detector_transfer import MODEL_SEEDS, TRACKS
from .training_size import SMALL, LARGE
from .uncertainty import bands

REPETITIONS = 5000
OUTCOMES = ("auroc", "macro_f1")


def frozen(root, run, seed, scale=False):
    trial = identifier(run) + '-' + str(seed)
    folder = root / 'transfer60-v1' / trial
    receipt = read(folder / 'verification.json')
    expected = {'plan.json', 'learning-curve.json', 'best-state.pt', 'validation.json',
                'diagnostic_only.json', *(slug + '.json' for slug in TRACKS)}
    ensure(receipt["trial"] == trial and set(receipt['files']) == expected, "Missing transfer artifact")
    for filename, sha in receipt["files"].items():
        ensure(filehash(folder / filename) == sha, "Transfer hash mismatch " + filename)
    plan = read(folder / 'plan.json')
    curve = read(folder / 'learning-curve.json')
    expected = 150 if run == LARGE else 25
    ensure(plan["run"] == run and plan["seed"] == seed and len(curve) == 5 and
           max(curve, key=lambda x:x["validation_auc_first"]) == receipt["best"] and
           plan["updates_planned"] == 5*expected and len(plan["train"]) == 4*expected and
           [c["successful_updates"] for c in curve] == [expected*i for i in range(1,6)], "Training identity")
    fixed = {k:v for k, v in plan.items() if k not in ('seed','run','length','source','train','validation')}
    for part in ('train', 'validation'):
        fixed[part] = [{k:v for k,v in row.items() if not row['label'] or k not in ('sha','length')}
                       for row in plan[part]]
    if scale:
        initial = read(root / 'transfer60-v1' / (SMALL+'-'+str(seed)) / 'plan.json')
        ensure(plan['validation']==initial['validation'] and all(row in plan['train'] for row in initial['train'])
               and plan["kernel"] == initial["kernel"], "Invalid size comparison")
        for field in ("updates_planned","code","train"):
            fixed.pop(field)
    other = {slug:read(folder / (slug + '.json')) for slug in TRACKS}
    return hexdigest(canonical(fixed)), filehash(folder / 'verification.json'), other


def schedule(rows, y, track):
    """Sample topics, preserving the number of topics with each (H count, G count)."""
    groups, strata = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["group"]].append(i)
    for name in sorted(groups):
        indices = groups[name]
        k = int(y[indices].sum())
        strata[len(indices)-k, k].append(indices)
    seed = int(hexdigest(canonical(["scidat-topic-transfer-v1",track]))[:16], 16)
    rng = np.random.default_rng(seed)
    w = np.ones((REPETITIONS + 1, len(y)), dtype=np.int16)
    for _, values in sorted(strata.items()):
        n = len(values)
        draws = rng.multinomial(n, np.full(n, 1/n), size=REPETITIONS)
        for i, idx in enumerate(values):
            w[1:, idx] = draws[:, i, None]
    ensure(np.all(w @ y == 500) and np.all(w.sum(1) == 1000), "Unbalanced test resampling")
    spec = dict(seed=seed, strata={f"{h}+{g}":len(v) for (h,g),v in strata.items()}, groups=len(groups),
                weights_sha256=hexdigest(w.astype("<i2").tobytes()))
    return w, spec


def measure(y, s, w):
    """Weighted pair ranking with half-credit for ties. y=1 indicates machine."""
    ensure(s.shape == y.shape and np.isfinite(s).all(), "Score integrity")
    order = np.argsort(s, kind='stable')
    starts = np.flatnonzero(np.r_[True, np.diff(s[order]) != 0])
    positive = y[order]
    estimates = []
    for lo in range(0, len(w), 192):
        a = w[lo:lo+192, order]
        pos = np.add.reduceat(a * positive, starts, axis=1, dtype=np.int32)
        neg = np.add.reduceat(a * (1-positive), starts, axis=1, dtype=np.int32)
        wins = (pos * (neg.cumsum(1) - 0.5*neg)).sum(1)
        estimates.append(wins / (pos.sum(1)*neg.sum(1)))
    auc = np.concatenate(estimates)
    tp = w @ (y * (s >= 0))
    tn = w @ ((1-y) * (s < 0))
    wrong = w.sum(1)-tp-tn
    f1 = tp/(2*tp+wrong) + tn/(2*tn+wrong)
    for i in (0,1,len(w)-1):
        a = roc_auc_score(y,s,sample_weight=w[i])
        b = f1_score(y,s>=0,average='macro',sample_weight=w[i])
        ensure(np.allclose([a,b],[auc[i],f1[i]],atol=1e-12,rtol=0), "Score cross-check")
    return dict(auroc=auc,macro_f1=f1)


def describe(array):
    result = bands(array[1:])
    result['point'] = float(array[0])
    return result


def compare(root, study, names, seeds):
    scale = LARGE in names
    ensure(not scale or names == [SMALL,LARGE], "Use small then large V2 panels in a separate contrast")
    trials = {(run, seed):frozen(root, run, seed, scale) for run in names for seed in seeds}
    ensure(len({v[0] for v in trials.values()}) == 1, "Changed training settings, split or test")
    result = dict(arms=names, repeats=REPETITIONS, model_seeds=list(seeds), tracks={},
                  signatures={run+'-'+str(seed):v[1] for (run,seed),v in trials.items()},
                  code_sha256=filehash(Path(__file__)))
    for track in TRACKS:
        docs = trials[names[0], seeds[0]][2][track]["records"]
        ensure(all(v[2][track]["records"] == docs for v in trials.values()), "Unpaired external test")
        y = np.array([r['label'] for r in docs],dtype=np.int32)
        ensure(len(docs) == len({r['source_id'] for r in docs}) == 1000 and y.sum() == 500, "Wrong test")
        w, spec = schedule(docs, y, track)
        out = dict(topics=spec, records_sha256=hexdigest(canonical(docs)), protocols={})
        for how in ("whole", "first"):
            runs = defaultdict(list)
            for (name, seed), (_, _, other) in trials.items():
                values = other[track]["predictions"][how]
                arr = measure(y, np.asarray(values["scores"]), w)
                ensure(all(math.isclose(arr[k][0],values[k],abs_tol=1e-12) for k in OUTCOMES),
                       "Unexpected point score")
                runs[name].append(arr)
            table = {}
            def summarize(key, xs):
                table[key] = {}
                for metric in OUTCOMES:
                    mat = np.stack([e[metric] for e in xs])
                    table[key][metric] = dict(by_seed=[describe(row) for row in mat],
                                              average=describe(mat.mean(0)))
                a, b = [table[key][k]['average'] for k in OUTCOMES]
                print(track, how, key, *[[round(v,5) for v in (t['point'],t['q'][0],t['q'][2])]
                                          for t in (a,b)],flush=True)
            for pos, run in enumerate(names):
                summarize(run, runs[run])
                for other in names[:pos]:
                    summarize(run+" minus "+other,
                              [{k:a[k]-b[k] for k in OUTCOMES}
                               for a,b in zip(runs[run],runs[other],strict=True)])
            out["protocols"][how] = table
        result["tracks"][track] = out
    target = root / 'transfer60-v1/contrasts' / identifier(study) / 'summary.json'
    if target.exists():
        ensure(read(target)==result, "Use a fresh contrast ID")
    else:
        save(target, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('study')
    parser.add_argument('names',nargs='+')
    number = parser.add_mutually_exclusive_group()
    number.add_argument('--all-seeds',action='store_true')
    number.add_argument('--two-seeds',action='store_true')
    opt = parser.parse_args()
    ensure(len(set(opt.names))==len(opt.names), "Duplicate contrast")
    os.umask(0o077)
    root = opt.root.resolve(strict=True)
    with lock(root / 'checks/transfer-comparison.lock'):
        compare(root, opt.study, opt.names, MODEL_SEEDS[:3 if opt.all_seeds else 2 if opt.two_seeds else 1])


if __name__ == '__main__':
    main()
