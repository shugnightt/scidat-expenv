"""Differences and interaction on one balanced intersection with synchronized parent draws."""
import argparse
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import draws_for, REPEATS, BOOTSTRAP_SEED
from pipeline.io import filehash, lock, read
from .materialize import ARMS
from .paired_grid import members
from .replication import ensure, seal
from .uncertainty import bands, SCORES

STUDY = "grid-four41-v1"
ORDER = [ARMS[k] for k in ("plain-low","specialist-request","evidence","specialist-evidence")]
KEYS = (*SCORES, "wasserstein", "delta")
# Positive coefficients on control. Positive reductions are improvements except for signed delta.
WEIGHTS = {
    "writer_on_request": (1,-1,0,0),
    "writer_on_evidence": (0,0,1,-1),
    "writer_mean": (0.5,-0.5,0.5,-0.5),
    "brief_on_plain": (1,0,-1,0),
    "brief_on_specialist": (0,1,0,-1),
    "brief_mean": (0.5,0.5,-0.5,-0.5),
    "writer_gain_more_on_evidence": (-1,1,1,-1),
}


def compare(points, samples):
    """Average two contrasts of scores. This is not a score for a mixture of arms."""
    ensure(points.shape == (4,len(KEYS)) and samples.shape[1:] == points.shape
           and np.isfinite(points).all() and np.isfinite(samples).all(), "Incomplete design")
    out = {}
    for key, weight in WEIGHTS.items():
        changes = np.einsum("a,dam->dm", weight, samples)
        point = np.asarray(weight) @ points
        out[key] = dict(point=point.tolist(), bands=[bands(z) for z in changes.T],
                        down=(changes>0).sum(axis=0).tolist(),
                        joint=int((changes[:,:3]>0).all(axis=1).sum()),
                        reverse=int((changes[:,:3]<0).all(axis=1).sum()))
    directions = (samples[:,[0,2],:3] - samples[:,[1,3],:3]) > 0
    out["writer_joint_both"] = int(directions.all(axis=(1,2)).sum())
    return out


def resolve(root, fmt):
    dest = root/"assessment/paired-grid"/STUDY
    parents, spec = members(root, ORDER)
    roster = read(dest/"roster.json")
    ensure(roster["names"] == ORDER and all(roster[k] == v for k,v in spec.items()), "Roster drift")
    out = dict(roster=filehash(dest/"roster.json"), code=filehash(Path(__file__)),
               fmt=fmt, order=ORDER, columns=list(KEYS), weights={k:list(v) for k,v in WEIGHTS.items()},
               scopes={})
    for scope in ("ALL","ru","en"):
        folder = dest/fmt/scope.upper()
        doc = read(folder/"summary.json")
        chosen = [p for p in parents if scope=="ALL" or p["lang"]==scope]
        ensure(doc["names"] == ORDER and doc["scope"] == scope.upper() and doc["fmt"] == fmt
               and doc["parents"] == [p["source_id"] for p in chosen]
               and doc["draws_sha256"] == filehash(folder/"draws.npz") and doc["repeats"]==REPEATS
               and doc["seed"] == BOOTSTRAP_SEED, "Unexpected draw order")
        for name in ORDER:
            meta = read(root/"assessment"/name/fmt/"summary.json")
            ensure(meta["observations_sha256"] == doc["inputs"][name] ==
                   filehash(root/"assessment"/name/fmt/"observations.jsonl"), "Source changed")
        points = []
        for name in ORDER:
            a = doc["arms"][name]
            m = a["native"]
            points.append([a["kl_tts"],abs(m["delta"]),m["kl_shuffle"],a["w1"],m["delta"]])
        points = np.array(points)
        result = dict(summary=filehash(folder/"summary.json"), n=len(chosen), points=points.tolist())
        with np.load(folder/"draws.npz",allow_pickle=False) as data:
            ensure(np.array_equal(draws_for(chosen,REPEATS,BOOTSTRAP_SEED),data["counts"]), "Different draws")
            for grid in ("fixed","adaptive"):
                keys = [("adaptive_tts" if grid=="adaptive" and k=="kl_tts" else k) for k in KEYS]
                samples = np.stack([np.stack([data[f"{j}_{k}"] for k in keys],axis=1)
                                    for j in range(4)],axis=1)
                item = compare(points, samples)
                previous = doc["changes"][ORDER[0]+"->"+ORDER[1]][grid]
                check = item["writer_on_request"]
                ensure(check["joint"] == previous["joint"] and check["down"][:3] == previous["improves"]
                       and all(check["bands"][i] == previous["bands"][k] for i,k in enumerate(SCORES)),
                       "Two-arm arithmetic did not reproduce")
                result[grid] = item
        out["scopes"][scope.upper()] = result
        print(fmt, scope, len(chosen), *[result["fixed"][k]["joint"] for k in WEIGHTS],
              "joint both", result["fixed"]["writer_joint_both"], result["adaptive"]["writer_joint_both"])
    seal(root/"assessment/factorial-41-v1"/(fmt+".json"), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fmt", choices=("whole","segments"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"assessment/factorial-41-v1/.lock"):
        resolve(root,args.fmt)
