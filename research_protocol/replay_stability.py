"""Paired source bootstrap for the available fixed replay16 conditions on all 80 pairs.

The point occupies row zero, never a bootstrap replicate. All scores, languages and
conditions share the same 5,000 draws within language by input length quintile.
Intervals are exploratory central percentiles, conditional on the observed generations.
"""
import argparse
from itertools import product
import os
from pathlib import Path
import tempfile

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from . import language_grid as lg, replay_analysis as ra, replay_input
from .assessment import ensure
from .replay_catalog import version
from .uncertainty import QUANT, SCORES

VERSION = "replay-stability-16-v1"
KEYS = ("v42", "v02", "v44", "v10", "v19", "v19b", "v11")
BASES = tuple(map(version, KEYS[:2]))
MODES = {"own": 4, "fixed": 0, "adaptive": 3}
TOL = 1e-12


def _source(root):
    folder = root / "assessment" / ra.VERSION
    data = read(folder / "latest.json")
    names = [identifier(k) for k in data["names"]]
    tag = hexdigest(canonical(names))
    frozen = folder / "snapshots" / tag
    ensure(names and len(set(names)) == len(names) and data["version"] == ra.VERSION
           and data["snapshot"] == tag and data["panel"] == replay_input.PANEL
           and data["n"] == 80 and data["comparison_tolerance"] == TOL
           and data == read(frozen / "results.json"), "Unverified replay snapshot")
    for key in ("cells.csv", "releases.csv"):
        ensure(filehash(frozen / key) == data["csv_sha256"][key], "Changed replay table")
    ensure(len(data["cells"]) == len(names)**2
           and {(c["ru"], c["en"]) for c in data["cells"]} == set(product(names, repeat=2))
           and all(c["n"] == 80 for c in data["cells"]), "Incomplete replay grid")
    keys = [k for k in KEYS if version(k) in names]
    ensure(keys, "No completed condition from the fixed replay list")
    return data, "-".join(keys), list(map(version, keys))


def _inventory(root, data, names):
    roles = replay_input.verify(root)
    stats, blocks, hashes = lg.inventory(root, {"full": dict(names=names, size=80, base=names[0])})
    spec = blocks["full"]
    parents = spec["parents"]
    ensure(len(roles) == len(parents) == 80 and set(roles) == {p["source_id"] for p in parents},
           "Expected the full registered 80")
    for p in parents:
        r = roles[p["source_id"]]
        ensure((r["panel"], r["h"], r["group"], r["lang"], r["quintile"]) ==
               (replay_input.PANEL, p["sha256"], p["duplicate_group"], p["lang"], p["quintile"]),
               "Parent registration changed")
    for name in names:
        proof = data["provenance"][name]
        cert = root / "assessment" / ra.VERSION / "certified" / (name + ".json")
        source = root / "assessment" / name / "whole"
        manifest = root / "lab/runs" / name / "result/input/manifest.json"
        ensure(proof == read(cert) and proof == dict(
            run=name, registration=hexdigest(canonical(roles)), signature=spec["signature"],
            observations=hashes[name], summary=filehash(source / "summary.json"),
            input=filehash(manifest), archive=filehash(root / "lab/exports" / (name + ".zip")),
            code=filehash(Path(ra.__file__))), "Changed certified replay inputs")
        for scope, n in ra.SCOPES.items():
            ref = data["releases"][name][scope]
            ensure(stats[name][scope][0] == n == ref["n_index"], "Incomplete scope")
            _check(stats[name][scope][1:], [ref[k] for k in lg.KEYS])
    return spec


def _check(got, expected):
    ensure(np.shape(got) == np.shape(expected) and np.allclose(got, expected, rtol=0., atol=TOL),
           "Replay point mismatch")


def _languages(root, spec, parents, weights):
    """Keep the original bilingual draw IDs. Compute each language on its own scale."""
    outputs = {}
    for lang in lg.LANG:
        subset = [p for p in parents if p["lang"] == lang]
        ids = [p["source_id"] for p in subset]
        w = weights[:, [p["lang"] == lang for p in parents]]
        arms = lg.read_block(root, spec, parents, lang)
        data = lg.ordered(arms, ids)
        # A zero raw shuffle mass is undefined, even with numerical smoothing.
        ensure(all(np.all(w @ side.T > 0) for side in data["shuffle"]), "Undefined shuffle draw")
        h, g, terms = lg.shuffle_terms(data["shuffle"], subset, w)
        ph, pg = (w @ side.T for side in data["perturbation"])
        ensure(np.all(ph > 0) and np.all(pg > 0), "Undefined delta draw")
        scores = []
        index = {sid: i for i, sid in enumerate(ids)}
        for i, rows in enumerate(arms.values()):
            tts = data["tts"][:, i]
            own = lg.own_grid(tts, tts[:, :0], [w])
            turns = terms[:, i] / h[:, None] + np.log(g[:, i] / h)[:, None]
            triple = np.column_stack((own, np.log(ph[:, i]) - np.log(pg[:, i]),
                                      np.median(np.maximum(turns, 0.), axis=1)))
            for ix in (1, len(w) - 1):
                drawn = [dict(r, occurrence=k) for r in rows
                         for k in range(w[ix, index[r["source_id"]]])]
                _check(triple[ix], lg.native(drawn)[1:])
            scores.append(triple)
        outputs[lang.upper()] = np.asarray(scores)
    return outputs


def _bands(values, keys):
    percentiles = np.quantile(values[1:], QUANT, axis=0, method="linear")
    return {key: dict(point=float(values[0, i]), q=percentiles[:, i].tolist())
            for i, key in enumerate(keys)}


def _wins(a, b):
    # Match replay_analysis, including equality at the precision threshold.
    return np.all(a + TOL < b, axis=1)


def _describe(triple, controls, components=None):
    """Use signed delta for reporting and its magnitude for every strict comparison."""
    x = np.abs(triple)
    values = np.column_stack((triple, x[:, 1]))
    result = dict(metrics=_bands(values, (*lg.KEYS, "abs_delta")), versus={})
    for name, reference in controls.items():
        ref = np.abs(reference)
        win, reverse = _wins(x, ref), _wins(ref, x)
        result["versus"][name] = dict(
            point=bool(win[0]), joint=int(win[1:].sum()), reverse=int(reverse[1:].sum()),
            gain=_bands(ref - x, SCORES))
    if components is not None:
        left, right = map(np.abs, components)
        both = _wins(x, left) & _wins(x, right)
        result.update(both_point=bool(both[0]), both=int(both[1:].sum()))
    return result


def _summarize(names, raw, languages):
    pairs = list(product(names, repeat=2))
    diag = {name: pairs.index((name, name)) for name in names}
    controls = [k for k in BASES if k in names]
    cells = [dict(ru=ru, en=en) for ru, en in pairs]
    for mode, col in MODES.items():
        x = raw[:, :, [col, 1, 2]]
        refs = {k: x[diag[k]] for k in controls}
        for i, (ru, en) in enumerate(pairs):
            parts = (x[diag[ru]], x[diag[en]]) if ru != en else None
            cells[i][mode] = _describe(x[i], refs, parts)
    releases = {k: {"ALL": cells[diag[k]]["own"]} for k in names}
    for scope, scores in languages.items():
        refs = {k: scores[names.index(k)] for k in controls}
        for k, row in zip(names, scores, strict=True):
            releases[k][scope] = _describe(row, refs)
    return cells, releases


def _verify_points(result, data):
    names = result["names"]
    common = set(names) == set(data["names"])
    if common:
        _check(result["common_edges"], data["common_edges"])
    expected = {(c["ru"], c["en"]): c for c in data["cells"]}
    ensure([(c["ru"], c["en"]) for c in result["cells"]] == list(product(names, repeat=2)),
           "Incomplete bootstrap grid")
    for c in result["cells"]:
        ref = expected[c["ru"], c["en"]]
        for mode in MODES if common else ("own",):
            key = "kl_tts" if mode == "own" else "common_kl_tts"
            wins = "beats_both" if mode == "own" else "common_beats_both"
            _check([c[mode]["metrics"][k]["point"] for k in lg.KEYS],
                   [ref[key], ref["delta"], ref["kl_shuffle"]])
            ensure(c[mode].get("both_point", False) == ref[wins], "Inconsistent joint win")
    for name in names:
        for scope in ra.SCOPES:
            row, ref = result["releases"][name][scope], data["releases"][name][scope]
            _check([row["metrics"][k]["point"] for k in lg.KEYS], [ref[k] for k in lg.KEYS])
    return common


def _build(root, stage, data, names, spec, tag):
    # evaluate also writes a historical description without tie tolerance. It stays
    # in the temporary directory. Rebuild all reported comparisons from raw values.
    grid = lg.evaluate(root, stage, "grid", spec, spec)
    roster = read(stage / "grid-roster.json")
    parents = roster["parents"]
    ensure(parents == spec["parents"] and len(parents) == grid["n"] == 80
           and roster["columns"] == [list(pair) for pair in product(names, repeat=2)],
           "Bootstrap roster changed")
    with np.load(stage / "grid.npz", allow_pickle=False) as archive:
        weights, raw = archive["weights"], archive["values"]
    ensure(raw.shape == (len(names)**2, lg.REPEATS + 1, 5) and np.isfinite(raw).all()
           and np.array_equal(weights[0], np.ones(80)) and np.array_equal(
               weights[1:], lg.draws_for(parents, lg.REPEATS, lg.BOOTSTRAP_SEED)),
           "Unexpected bootstrap draws")
    _check(raw[:, 0, 0], raw[:, 0, 3])
    languages = _languages(root, spec, parents, weights)
    ensure(all(np.isfinite(v).all() for v in languages.values()), "Non-finite language scores")
    cells, releases = _summarize(names, raw, languages)
    out = stage / "verified"
    out.mkdir()
    np.savez_compressed(out / "languages.npz", **languages)
    for file in ("grid.npz", "grid-roster.json"):
        (stage / file).rename(out / file)
    result = dict(version=VERSION, snapshot=tag, panel=replay_input.PANEL, n=80, names=names,
                  analysis_snapshot=data["snapshot"], analysis_sha256=hexdigest(canonical(data)),
                  provenance={k: data["provenance"][k] for k in names},
                  code=filehash(Path(__file__)), language_grid_code=filehash(Path(lg.__file__)),
                  numpy=np.__version__, seed=lg.BOOTSTRAP_SEED, repeats=lg.REPEATS,
                  strata=["lang", "quintile"], quantiles=list(QUANT), quantile_method="linear",
                  comparison_tolerance=TOL, gain="reference minus candidate, absolute delta",
                  baselines=[k for k in BASES if k in names], common_edges=grid["edges"],
                  point_index=0, grid_fields=["fixed_kl_tts", "delta", "kl_shuffle",
                                             "adaptive_kl_tts", "own_kl_tts"],
                  language_fields=list(lg.KEYS), cells=cells, releases=releases,
                  files={f.name: filehash(f) for f in out.iterdir()})
    result["common_checked_at_creation"] = _verify_points(result, data)
    save(out / "results.json", result)
    save(out / "seal.json", dict(results=filehash(out / "results.json")))
    return out


def launch(root):
    root = Path(root).resolve(strict=True)
    target = root / "assessment" / VERSION
    with lock(target / ".lock"):
        data, tag, names = _source(root)
        spec = _inventory(root, data, names)
        snapshot = target / "snapshots" / tag
        if not snapshot.exists():
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=snapshot.parent) as tmp:
                _build(root, Path(tmp), data, names, spec, tag).rename(snapshot)
        path = snapshot / "results.json"
        ensure(read(snapshot / "seal.json") == dict(results=filehash(path)), "Changed stability seal")
        result = read(path)
        ensure(result["version"] == VERSION and result["names"] == names
               and result["snapshot"] == tag and result["repeats"] == lg.REPEATS
               and result["provenance"] == {k: data["provenance"][k] for k in names}
               and result["files"] == {k: filehash(snapshot / k)
                                       for k in ("grid.npz", "grid-roster.json", "languages.npz")},
               "Changed stability snapshot")
        common = _verify_points(result, data)
        print("verified", tag, len(result["cells"]), "cells", lg.REPEATS, "draws",
              "common_checked", common, path, filehash(path), flush=True)
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    launch(args.root)
