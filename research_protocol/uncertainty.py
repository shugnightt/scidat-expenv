"""Document-level sampling with the original 128 orders, fixed and re-estimated TTS grids."""
import argparse
from io import BytesIO
from pathlib import Path
import math
import os

import numpy as np
from measurement.bootstrap import (BOOTSTRAP_SEED, ORIGINS, REPEATS, bootstrap_index,
                                   draws_for, make_schedule)
from measurement.statistics import tts_histogram, delta_shift, index_shuffle
from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save, write_bytes
from research_reproduction.sampling import stream_jsonl
from .assessment import ensure, statistics

SCORES = ('kl_tts', 'abs_delta', 'kl_shuffle')
QUANT = (0.025, 0.5, 0.975)


def load(folder):
    source = folder / 'observations.jsonl'
    name = 'summary.json' if (folder / 'summary.json').is_file() else 'primary.json'
    stats = read(folder / name)
    ensure(filehash(source) == stats["observations_sha256"], "Observation hash mismatch")
    rows = list(stream_jsonl(source))
    ensure(len({(r["source_id"], r['origin']) for r in rows}) == len(rows), "Repeated observation")
    return [r for r in rows if r.get("official", True)], stats


def mean_by_group(rows, weights, origin, key):
    indices = [i for i, r in enumerate(rows) if r["origin"] == origin and r[key] is not None]
    values = np.asarray([rows[i][key] for i in indices], dtype=float)
    counts = weights[:, indices]
    n = counts.sum(axis=1)
    return np.divide(counts @ values, n, out=np.full(len(n), np.nan), where=n > 0)


def distribution(rows, weights, edges):
    """Fixed-grid asymmetry, signed difference, JS and exact weighted 1D Wasserstein."""
    good = [i for i, r in enumerate(rows) if r['tts'] is not None]
    good.sort(key=lambda i: rows[i]["tts"])
    xs = np.asarray([rows[i]["tts"] for i in good], dtype=float)
    empty = np.full(len(weights), np.nan)
    if not len(xs):
        return dict.fromkeys(('kl_tts', 'signed_tts', 'jsd', 'wasserstein'), empty)
    cells = np.searchsorted(edges[1:-1], xs, side='right')
    freqs, cumulative = [], []
    for side in ORIGINS:
        counts = weights[:, good] * np.array([rows[i]["origin"] == side for i in good])
        total = counts.sum(axis=1).astype(float)
        total[total == 0] = np.nan
        bins = np.column_stack([counts[:, cells == j].sum(axis=1) for j in range(12)])
        freqs.append((bins + 0.5) / (total[:, None] + 6.0))
        cumulative.append(counts.cumsum(axis=1) / total[:, None])
    p, q = freqs
    a, b = cumulative
    w1 = np.abs(a[:, :-1] - b[:, :-1]) @ np.diff(xs)
    signed = np.sum((p + q) * (np.log(p) - np.log(q)), axis=1)
    mid = (p + q) * 0.5
    js = 0.5 * (p * np.log(p / mid) + q * np.log(q / mid)).sum(axis=1)
    return dict(kl_tts=abs(signed), signed_tts=signed, jsd=js, wasserstein=w1)


def changing_grid(rows, weights):
    """Repeat the complete grid selection, including changes in the endpoints."""
    columns = [[i for i, r in enumerate(rows) if r['origin'] == o and r["tts"] is not None] for o in ORIGINS]
    values = [np.array([rows[i]['tts'] for i in indices]) for indices in columns]
    out = []
    for w in weights:
        h, g = (np.repeat(v, w[indices]) for v, indices in zip(values, columns, strict=True))
        out.append(tts_histogram(h, g, bins=12, alphas=(0.5,))["profiles"][0]["value"])
    return np.asarray(out, dtype=float)


def order_index(rows, weights):
    schedules, labels = {}, {}
    for side in ORIGINS:
        indices = [i for i, r in enumerate(rows) if r["origin"] == side and r["shuffle"] is not None]
        if not indices:
            return np.full(len(weights), np.nan)
        labels[side] = weights[:, indices]
        schedules[side] = make_schedule([rows[i] for i in indices], labels[side].max(axis=0), side)
    output = [bootstrap_index(schedules, {o: labels[o][i] for o in ORIGINS}) for i in range(len(weights))]
    return np.asarray(output, dtype=float)


def check_measurements(rows, weights, arrays, edges):
    for i in sorted({0, 1, len(weights)-1}):
        draw = [dict(r, occurrence=k) for r, count in zip(rows, weights[i], strict=True) for k in range(count)]
        sides = [[r for r in draw if r["origin"] == o] for o in ORIGINS]
        tts = [[r["tts"] for r in side if r["tts"] is not None] for side in sides]
        t = tts_histogram(*tts, edges=edges if len(edges) else None)
        means = [[r["perturbation"] for r in side if r['perturbation'] is not None] for side in sides]
        delta = delta_shift(*[np.mean(m) if m else None for m in means])[0]
        shuffle = index_shuffle(draw)['value']
        p = t['profiles'][0]
        oracle = dict(kl_tts=p["value"], jsd=p["jsd"], wasserstein=t["wasserstein"],
                      delta=delta, kl_shuffle=shuffle,
                      adaptive_tts=tts_histogram(*tts)['profiles'][0]["value"])
        for name, value in oracle.items():
            got = arrays[name][i]
            ensure(np.isnan(got) if value is None else math.isclose(value, got, abs_tol=1e-12, rel_tol=1e-11),
                   f"Independent scalar check failed for {name} row {i}: {value} vs {got}")


def compute(rows, weights):
    ref = statistics(rows)
    extended = np.concatenate((np.ones((1, len(rows)), dtype=weights.dtype), weights))
    scores = distribution(rows, extended, ref['edges'])
    scores['adaptive_tts'] = changing_grid(rows, extended)
    h, g = (mean_by_group(rows, extended, o, 'perturbation') for o in ORIGINS)
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = np.where((h > 0) & (g > 0), np.log(h)-np.log(g), np.nan)
    scores.update(delta=delta, abs_delta=np.abs(delta), kl_shuffle=order_index(rows, extended))
    check_measurements(rows, extended, scores, ref['edges'])
    ref['abs_delta'] = abs(ref["delta"]) if ref['delta'] is not None else None
    ref['signed_tts'] = ref['forward'] - ref['reverse'] if ref['forward'] is not None else None
    ref['adaptive_tts'] = ref['kl_tts']
    return ref, {k: v[1:] for k, v in scores.items()}


def bands(values):
    raw = values[np.isfinite(values)]
    return dict(n=len(raw), q=np.quantile(raw, QUANT).tolist() if len(raw) else [], total=len(values))


def difference(left, right):
    delta = {k: left[k] - right[k] for k in left}
    trio = np.column_stack([delta[k] for k in SCORES])
    ok = np.isfinite(trio).all(axis=1)
    return dict(bands={k: bands(t) for k, t in delta.items()}, defined=int(ok.sum()),
                improves=[int(n) for n in (trio[ok] > 0).sum(axis=0)],
                joint=int((trio[ok] > 0).all(axis=1).sum()),
                reverse=int((trio[ok] < 0).all(axis=1).sum()))


def persist(dirpath, summary, arrays):
    buf = BytesIO()
    np.savez_compressed(buf, **arrays)
    write_bytes(dirpath / 'draws.npz', buf.getvalue())
    summary.update(draws_sha256=hexdigest(buf.getvalue()), code_sha256=filehash(Path(__file__)))
    save(dirpath / 'summary.json', summary)


def population(root, name):
    rows, _ = load(root / "assessment" / identifier(name) / 'whole')
    meta = {r["pair_id"]:r for r in rows if r["origin"] == 'human'}
    ensure(len(rows) == 2*len(meta) and set(meta) == {r["pair_id"] for r in rows}, "Lost full pair")
    return meta


def paired(root, names, fmt, lang, destination):
    meta = [population(root, run) for run in names]
    ids = sorted(set.intersection(*(set(m) for m in meta)))
    ids = [i for i in ids if lang == 'ALL' or meta[0][i]['lang'].upper() == lang]
    ensure(len(ids) >= 2, 'No common parents')
    for i in ids:
        ensure(len({(m[i]["text_sha256"], m[i]["lang"], m[i]["quintile"]) for m in meta}) == 1, "Changed parent")
    parents = [meta[0][i] for i in ids]
    counts = draws_for(parents, REPEATS, BOOTSTRAP_SEED)
    by_id = {i:j for j, i in enumerate(ids)}
    summary = dict(parents=ids, fmt=fmt, scope=lang, counts_sha256=hexdigest(counts.astype("<i4").tobytes()),
                   seed=BOOTSTRAP_SEED, repeats=REPEATS, names=names, arms={}, changes={})
    archive = dict(counts=counts)
    by_name = {}
    identities = set()
    for pos, run in enumerate(names):
        rows, src = load(root / "assessment" / identifier(run) / fmt)
        rows = [r for r in rows if r["pair_id"] in by_id]
        ensure(rows, "No common samples")
        identities.update(r['measurement_signature'] for r in rows)
        human = {(r['pair_id'], r['ordinal']): r for r in rows if r["origin"] == "human"}
        if pos == 0:
            baseline = human
        ensure(set(human) == set(baseline) and all(r['text_sha256'] == baseline[k]['text_sha256']
               for k, r in human.items()), 'Human membership or text changed')
        mismatches = {v: sum(r[v] != baseline[k][v] for k, r in human.items())
                      for v in ('source_id', 'tts', 'phd', 'mle', 'perturbation', 'shuffle')}
        if fmt == 'whole':
            ensure(not any(mismatches.values()), "Human observation not reproducible: " + str(mismatches))
        w = counts[:, [by_id[r['pair_id']] for r in rows]]
        ref, scores = compute(rows, w)
        by_name[run] = scores
        archive.update({str(pos) + '_' + k: v for k, v in scores.items()})
        summary['arms'][run] = dict(input_sha256=src["observations_sha256"], point=ref,
                                    human_differences=mismatches, bands={k:bands(v) for k,v in scores.items()})
        print(fmt, lang, run, len(ids), ref["n"], [round(ref[k], 6) for k in SCORES],
              "H differences", mismatches, flush=True)
        for before in names[:pos]:
            info = difference(by_name[before], scores)
            summary["changes"][before + "->" + run] = info
            print('change', before, 'to', run, 'improves', info["improves"], 'joint', info['joint'],
                  'intervals', [[round(x, 5) for x in info["bands"][k]['q'][::2]] for k in SCORES], flush=True)
    ensure(len(identities) == 1, "Different protocols")
    persist(destination / fmt / lang, summary, archive)


def match_external(root, slug, size, destination):
    """Without replacement. Preserve the native language and equal class counts."""
    rows, src = load(root / 'assessment/external' / identifier(slug))
    ensure(len({r['lang'] for r in rows}) == 1, 'Expected one language per frozen track')
    rng_seed = int(hexdigest(canonical(['scidat-size-v1', slug, size]))[:16], 16)
    rng = np.random.default_rng(rng_seed)
    n = 1000
    w = np.zeros((n, len(rows)), np.int32)
    for o in ORIGINS:
        candidates = [i for i, row in enumerate(rows) if row['origin'] == o]
        ensure(len(candidates) == 500, 'Not a full external test')
        for d in range(n):
            w[d, rng.choice(candidates, size=size, replace=False)] = 1
    ref, scores = compute(rows, w)
    info = dict(benchmark=slug, input_sha256=src['observations_sha256'], language=rows[0]['lang'],
                n=size, point=ref, seed=rng_seed, repeats=n, exclusions=src['exclusions'],
                bands={k: bands(x) for k, x in scores.items()})
    persist(destination / slug / str(size), info, dict(counts=w, **scores))
    print(slug, size, *[[round(t, 5) for t in info['bands'][name]['q']]
                        for name in ('adaptive_tts', 'abs_delta', 'kl_shuffle')], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument("study")
    parser.add_argument('names', nargs='+')
    parser.add_argument('--external', action='store_true')
    parser.add_argument('--formats', choices=['whole', 'segments'], nargs='+', default=['whole', 'segments'])
    parser.add_argument('--scopes', choices=['ALL', 'RU', 'EN'], nargs='+', default=['ALL', 'RU', 'EN'])
    opt = parser.parse_args()
    os.umask(0o077)
    destination = opt.root / "assessment/uncertainty" / identifier(opt.study)
    signature = dict(names=opt.names, external=opt.external, engine=filehash(Path(__file__)))
    with lock(destination / ".lock"):
        seal = destination / "spec.json"
        if seal.exists():
            ensure(read(seal) == signature, "Use a new study ID")
        else:
            save(seal, signature)
        if opt.external:
            for name in opt.names:
                for size in (30, 60):
                    match_external(opt.root, name, size, destination)
        else:
            for fmt in opt.formats:
                for scope in opt.scopes:
                    paired(opt.root, opt.names, fmt, scope, destination)


if __name__ == '__main__':
    main()
