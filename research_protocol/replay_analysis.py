"""Refresh complete 40 RU + 40 EN replay scores and every bilingual combination.

Run after assessment --whole-only. The explicit list is the entire set of
completed runs. No selection, replacement, balancing losses or segment rows
are allowed here. The common TTS range belongs to this snapshot only.
"""
import argparse
from collections import Counter
import csv
import io
from itertools import product
import math
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import ORIGINS, make_schedule
from measurement.statistics import delta_shift, tts_histogram
from pipeline.analysis import bin_edges
from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save, write_bytes
from pipeline.segment_source import check_receipt, open_parent
from . import language_grid as lg, replay_input
from .assessment import ensure, pack, reconcile_full, statistics
from .independent_primary import scalar
from .paired_grid import members, verify_group
from .replication import seal
from .uncertainty import load

VERSION = "replay-analysis-16-v1"
SCOPES = {"ALL": 80, "RU": 40, "EN": 40}
POINTS = ("kl_tts", "delta", "kl_shuffle", "forward", "reverse", "wasserstein")
TOL = 1e-12


def _check_points(got, expected):
    lg.check([got[k] for k in POINTS], [expected[k] for k in POINTS])


def _panel(root, names, roles):
    parents, info = members(root, names)
    ensure(len(roles) == len(parents) == 80 and {p["source_id"] for p in parents} == set(roles)
           and Counter(p["lang"] for p in parents) == {"ru": 40, "en": 40}
           and len({p["sha256"] for p in parents}) == 80, "Expected exactly 80 registered pairs")
    for p in parents:
        r = roles[p["source_id"]]
        ensure((r["panel"], r["h"], r["group"], r["lang"], r["quintile"]) ==
               (replay_input.PANEL, p["sha256"], p["duplicate_group"], p["lang"], p["quintile"]),
               "Parent does not match replay registration")
    return parents, info


def _csv(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def _certify(root, folder, name, roles, registered, arm, signature):
    """Revalidate all input digests. A pinned release need not be inflated twice."""
    source = root / "assessment" / name / "whole"
    rows, summary = load(source)
    archive = root / "lab/exports" / (name + ".zip")
    receipt = read(archive.with_suffix(".receipt.json"))
    check_receipt(receipt, name)
    ensure(arm["assigned"] == arm["official"] == 80 and len(rows) == 160
           and summary["observations_sha256"] == arm["observations"]
           and all(r["official"] is True and r["ordinal"] == 0 and r["status"] == "ok"
                   and not r["reason"] for r in rows), "Incomplete whole assessment")
    ensure(receipt["size"] == archive.stat().st_size and receipt["sha256"] == filehash(archive),
           "Replay archive changed")
    proof = dict(run=name, archive=receipt["sha256"], observations=arm["observations"],
                 summary=filehash(source / "summary.json"), input=arm["input"],
                 registration=hexdigest(canonical(roles)), signature=signature,
                 code=filehash(Path(__file__)))
    checkpoint = folder / "certified" / (name + ".json")
    if checkpoint.exists():
        ensure(read(checkpoint) == proof, "A previously certified release changed")
        return rows, summary["metrics"], proof

    with open_parent(archive) as parent:
        ensure(parent.run_id == name and parent.conditions["synthetic"] is False
               and parent.conditions["dataset_id"] == replay_input.PANEL
               and parent.lineage == summary["input"]
               and parent.lineage["input_manifest_sha256"] == arm["input"]
               and parent.json("input/manifest.json") == registered, "Wrong release provenance")
        cohort = parent.json("cohort.json")
        ensure(len(cohort) == 80 and {c["source_id"] for c in cohort} == set(roles), "Cohort mismatch")
        for c in cohort:
            sid = c["source_id"]
            hashes = arm["identities"][sid]
            ensure(c["status"] == "ok" and not c["reason"] and c["lang"] == roles[sid]["lang"]
                   and c["source_sha256"] == hashes["human"] == parent.files[c["source_path"]]["sha256"]
                   and c["article_sha256"] == hashes["generated"] == parent.files[c["article_path"]]["sha256"],
                   "Unverified pair identity")
        # Reconstruct the exact assessment file, including order and all coverage fields.
        original = parent.json("measurements.json")
        projected = [pack(r, r["source_id"], roles[r["source_id"]]["quintile"]) for r in original]
        ensure(len(projected) == 160 and projected == rows and
               hexdigest(b"".join(canonical(r) + b"\n" for r in projected)) == proof["observations"],
               "Measurements differ from the archive")
        released = {s["scope"]: s for s in parent.json("tables/summary.json")}
    for scope, n in SCOPES.items():
        group = [r for r in rows if scope == "ALL" or r["lang"].upper() == scope]
        got = statistics(group)
        ensure(got["n_index"] == n and got["n"] == [n, n] and got == summary["metrics"][scope],
               "Assessment does not reproduce")
        reconcile_full(got, released[scope])
        _check_points(got, scalar(group))
    seal(checkpoint, proof)
    return rows, summary["metrics"], proof


def _shuffle(data, orders):
    """Same 128 independently ordered H/G vectors as index_shuffle, no missing rows."""
    masses = []
    for values, order in zip(data, orders, strict=True):
        epsilon_values = values + 1e-10
        masses.append(epsilon_values[order] / math.fsum(epsilon_values))
    h, g = masses
    each = h * (np.log(h) - np.log(g))
    return float(np.median([max(0., math.fsum(row)) for row in each]))


def grid(samples, parents, releases):
    """Assemble complete language blocks. Verify every cell by independent composition."""
    ids = [p["source_id"] for p in parents]
    names = list(samples)
    data = lg.ordered(samples, ids)
    edges = bin_edges(data["tts"].ravel(), 12)
    # No class or language thinning. All methods use the very same 80 keys.
    jobs = [dict(p, shuffle=v) for p, v in zip(parents, data["shuffle"][0, 0], strict=True)]
    orders = [make_schedule(jobs, np.ones(80, dtype=int), origin)["order"] for origin in ORIGINS]
    lang = np.array([p["lang"] for p in parents])
    terms = []
    for key in lg.LANG:
        ps = [p for p in parents if p["lang"] == key]
        block = {k: v[:, :, lang == key] for k, v in data.items()}
        terms.append(lg.prepare(block, ps, np.ones((1, len(ps)), dtype=int), edges, edges[None, :]))
    cells = []
    for i, j in product(range(len(names)), repeat=2):
        ru, en = names[i], names[j]
        x = {k: np.where(lang == "ru", v[:, i], v[:, j]) for k, v in data.items()}
        h, g = x["tts"]
        own = tts_histogram(h, g)
        native = own["profiles"][0]
        fixed = tts_histogram(h, g, edges=edges)["profiles"][0]
        delta, error, _ = delta_shift(*x["perturbation"].mean(axis=1))
        ensure(error is None, "Undefined joint shift")
        index = _shuffle(x["shuffle"], orders)
        lg.check([fixed["value"], delta, index], lg.combine(*terms, i, j)[0, :3])
        cell = dict(ru=ru, en=en, n=80, kl_tts=native["value"], delta=delta,
                    abs_delta=abs(delta), kl_shuffle=index, w1=own["wasserstein"],
                    forward=native["forward"], reverse=native["reverse"],
                    common_kl_tts=fixed["value"], common_forward=fixed["forward"],
                    common_reverse=fixed["reverse"])
        if i == j:
            _check_points(dict(cell, wasserstein=cell["w1"]), releases[ru]["ALL"])
        elif (i, j) in ((0, len(names)-1), (len(names)-1, 0)):
            combined = [r for key, name in (("ru", ru), ("en", en))
                        for r in samples[name] if r["lang"] == key]
            _check_points(dict(cell, wasserstein=cell["w1"]), scalar(combined))
        cells.append(cell)
    baseline = {c["ru"]: c for c in cells if c["ru"] == c["en"]}
    for c in cells:
        for key, out in (("kl_tts", "beats_both"), ("common_kl_tts", "common_beats_both")):
            c[out] = all(c[m] + TOL < baseline[k][m] for k in (c["ru"], c["en"])
                         for m in (key, "abs_delta", "kl_shuffle"))
    return edges.tolist(), cells


def launch(root, names):
    root = Path(root).resolve(strict=True)
    names = [identifier(k) for k in names]
    ensure(names and len(set(names)) == len(names), "Provide distinct completed release IDs")
    folder = root / "assessment" / VERSION
    with lock(folder / ".lock"):
        roles = replay_input.verify(root)
        registered = read(root / "datasets" / replay_input.PANEL / "manifest.json")
        parents, info = _panel(root, names, roles)
        samples, releases, provenance = {}, {}, {}
        for name in names:
            samples[name], releases[name], provenance[name] = _certify(
                root, folder, name, roles, registered, info["arms"][name], info["signature"])
        verify_group(list(samples.values()), parents, "whole", info["signature"])
        edges, cells = grid(samples, parents, releases)
        tag = hexdigest(canonical(names))
        snapshot = folder / "snapshots" / tag
        native = [dict(run=name, scope=scope, n=n, **{k: releases[name][scope][k] for k in POINTS})
                  for name in names for scope, n in SCOPES.items()]
        files = {"cells.csv": _csv(cells), "releases.csv": _csv(native)}
        result = dict(version=VERSION, panel=replay_input.PANEL, n=80, names=names, snapshot=tag,
                      provenance=provenance, releases=releases, common_edges=edges,
                      csv_sha256={k: hexdigest(v) for k, v in files.items()},
                      comparison_tolerance=TOL, cells=cells)
        seal(snapshot / "results.json", result)
        for key, data in files.items():
            path = snapshot / key
            if path.exists():
                ensure(path.read_bytes() == data, "Frozen snapshot table changed")
            else:
                write_bytes(path, data)
        write_bytes(folder / "latest.csv", files["cells.csv"])
        write_bytes(folder / "latest-releases.csv", files["releases.csv"])
        save(folder / "latest.json", result)
        print("verified", len(releases), "releases", len(cells), "cells", tag,
              filehash(folder / "latest.json"), flush=True)
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("names", nargs="+")
    args = cli.parse_args()
    os.umask(0o077)
    launch(args.root, args.names)
