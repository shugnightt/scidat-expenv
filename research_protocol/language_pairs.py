"""Two-release intersections for both directions of every within-panel language switch.

This sensitivity analysis changes both support and the common range of TTS.
The original multi-release grids stay intact. All sources remain on the server.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import fsum, log
import os
from pathlib import Path

import numpy as np

from . import language_grid as lg
from .language_coverage import audit

VERSION = "whole-language-pairs-16-v1"


def components(rows, scores):
    """Language shares before normalisation, and KL between the shuffle shares."""
    out = {}
    for key in ("shuffle", "perturbation"):
        eps = 1e-10 if key == "shuffle" else 0
        totals = [[fsum(r[key] + eps for r in rows if r["lang"] == lang and r["origin"] == o)
                   for lang in lg.LANG] for o in ("human", "generated")]
        p, q = (a / (a + b) for a, b in totals)
        out[key] = [p, q]
        if key == "shuffle":
            v = p * log(p/q) + (1-p) * log((1-p)/(1-q))
            lg.ensure(-1e-12 <= v <= scores[2] + 1e-12, "Invalid KL decomposition")
            out["between"] = v
        else:
            lg.check(scores[1], log(sum(totals[0]) / sum(totals[1])))
    return out


def evaluate(root, folder, tag, pair, source):
    parents, info = lg.members(root, pair)
    for k in pair:
        lg.ensure(source[k] == info["arms"][k]["observations"], "Different source")
    spec = dict(names=list(pair), parents=parents, base=pair[0], signature=info["signature"])
    path = folder / (tag + ".json")
    if path.exists():
        b = lg.read(path)
        lg.ensure(b["roster"] == lg.filehash(folder/(tag+"-roster.json")), "Changed roster")
        roster = lg.read(folder/(tag+"-roster.json"))
        lg.ensure(roster["parents"] == lg.restrict(parents, parents) and
                  roster["columns"] == [[i, j] for i in pair for j in pair], "Wrong study")
    else:
        lg.evaluate(root, folder, tag, spec, spec)
        b = lg.read(path)
    counts = audit(folder, dict(blocks={tag:b}, repeats=lg.REPEATS))[tag]
    ru, en = [lg.read_block(root, spec, parents, lang) for lang in lg.LANG]
    for c, a in zip(b["cells"], counts):
        c["audit"] = a
        c["shares"] = components(ru[c["ru"]] + en[c["en"]], c["point"])
    with np.load(folder/(tag+".npz")) as stored:
        xyz = np.abs(stored["values"])
    for i in (1, 2):
        c = b["cells"][i]
        for mode, t in (("fixed", 0), ("adaptive", 3), ("own", 4)):
            gap = (np.minimum(xyz[0], xyz[3]) - xyz[i])[:, [t, 1, 2]]
            win = (gap > 1e-12).all(1)
            lg.ensure(c["audit"][mode][1:] == [int(win[1:].sum())]*2, "Both controls")
            c[mode]["strict"] = bool(win[0])
            c[mode]["bounds"] = np.quantile(gap[1:], [.025,.975], axis=0).tolist()
    return b


def main(root, workers):
    out = root / "assessment" / VERSION
    out.mkdir(exist_ok=True)
    source = root / "assessment" / lg.VERSION / "input.json"
    meta = lg.read(source)
    lg.ensure(meta["code"] == lg.filehash(Path(lg.__file__)) and
              meta["repeats"] == lg.REPEATS and meta["seed"] == lg.BOOTSTRAP_SEED, "Grid drift")
    tasks = [(f"{key}-{j:03d}", pair) for key, spec in meta["plan"].items()
             for j, pair in enumerate(combinations(spec["names"], 2))]
    lock = dict(source=lg.filehash(source), code=lg.filehash(Path(__file__)),
                tasks=[[tag, list(pair)] for tag, pair in tasks])
    lg.seal(out/"plan.json", lock)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {k:pool.submit(evaluate, root, out, k, pair, meta["observation_hashes"])
                for k, pair in tasks}
        results = {k:j.result() for k, j in jobs.items()}
    path = out / "language-pairs-16.json"
    lg.seal(path, dict(version=VERSION, plan=lock, blocks=results, repeats=lg.REPEATS))
    print("verified", len(tasks), path.stat().st_size, lg.filehash(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1,5), default=3)
    args = cli.parse_args()
    os.umask(0o077)
    main(args.root.resolve(strict=True), args.workers)
