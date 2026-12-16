"""Secondary segment diagnostic after a rejected complete-coverage comparison.

Keep every registered parent and segment. Only the denominator of the mean
lexical shift can differ from the segment count, as in assessment.statistics.
No imputation. Never write into a primary comparison. This sensitivity check
cannot qualify an arm for advancement.
"""
import argparse
import os
from pathlib import Path

from pipeline.io import filehash, lock, read
from .assessment import ensure
from .paired_grid import members, score
from .replication import seal
from .segment_remeasurement import report


def run(root, grid):
    base = root/"assessment/paired-grid"
    original = base/grid
    dest = base/("available-delta-"+grid)
    with lock(dest/".lock"):
        roster = read(original/"roster.json")
        names = roster["names"]
        parents,spec = members(root,names)
        ensure(all(roster[k]==v for k,v in spec.items()), "Different common panel")
        seal(dest/"roster.json",dict(roster, source=filehash(original/"roster.json"),
                                    diagnostic=filehash(Path(__file__))))
        for scope in ("ALL","RU","EN"):
            folder = dest/"segments"/scope
            primary = read(original/"whole"/scope/"summary.json")
            ensure(primary["parents"]==[p["source_id"] for p in parents
                                       if scope=="ALL" or p["lang"].upper()==scope], "Roster drift")
            if not (folder/"summary.json").exists():
                score(root,names,parents,"segments",scope,dest,spec["signature"],available_delta=True)
            data = read(folder/"summary.json")
            ensure("missing_perturbation" in data and data["parents"]==primary["parents"]
                   and data["draws_sha256"]==filehash(folder/"draws.npz"), "Invalid diagnostic")
        report(root,dest.name,available_delta=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("grid",choices=["grid52-v1","grid58-v1"])
    args=cli.parse_args()
    os.umask(0o077)
    run(args.root.resolve(strict=True),args.grid)
