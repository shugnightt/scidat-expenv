"""Preserve source checkpoints and link only dependency-verified rounds into an isolated study."""
from collections import Counter
import os
from pathlib import Path
import sys

from pipeline.io import canonical, filehash, hexdigest, lock, read
from .panel import ensure
from .repeat_operators import KEY, LEGACY, ROUNDS
from .replication import seal

NAME = "whole-ops-recovery-v1"
PANEL = ("iter002-continuation60-v1","iter034b-commission60-v1")


def digest(value):
    return hexdigest(canonical(value))


def build(source, target):
    plans = {}
    metadata = {}
    for run in PANEL:
        f = source/"plans"/(run+".json")
        plan = read(f)
        ensure(plan["key"]==KEY and plan["code"]==LEGACY and plan["rounds"]==ROUNDS,
               "Unexpected original code or number of repetitions")
        plans[run] = filehash(f)
        for key, row in plan["records"].items():
            ensure(metadata.setdefault(key,row)==row,"Duplicate document changed")
    ensure(len(metadata)==180,"Unexpected pilot input")
    for key, row in metadata.items():
        ensure(filehash(source/"operators"/(key+".json"))==row["manifest_sha256"],"Operator changed")
    selected = {}
    rejected = []
    counts = Counter()
    for turn in range(ROUNDS):
        before = source/"values"/str(turn)
        after = target/"values"/str(turn)
        after.mkdir(parents=True,exist_ok=True)
        for key, row in sorted(metadata.items()):
            name = key+".json"
            path = before/name
            dependency = digest([row["manifest_sha256"],turn,KEY,LEGACY])
            if not path.is_file():
                rejected.append([turn,key,None])
                continue
            record = read(path)
            ensure(record["payload_sha256"]==digest(record["value"]), "Corrupt checkpoint")
            if record["dependency_hash"]!=dependency:
                rejected.append([turn,key,filehash(path)])
                continue
            if (after/name).exists():
                ensure((after/name).samefile(path), "Refuse to replace an independent calculation")
            else:
                os.link(path,after/name)
            selected[f"{turn}/{key}"]=filehash(path)
            counts[str(turn)]+=1
    ensure(len(selected)+len(rejected)==ROUNDS*len(metadata),"Invalid census")
    seal(target/"audit.json",dict(legacy=LEGACY,plans=plans,selected=selected,recompute=rejected,
                                    code=filehash(Path(__file__))))
    print("verified exact unmodified",len(selected),"recompute",len(rejected),"per round",dict(counts),flush=True)


def revise(root):
    workspace = root/"repairs"/NAME
    source = root/"assessment"/KEY
    target = workspace/"assessment"/KEY
    target.mkdir(parents=True,exist_ok=True)
    links = [(root/"code",workspace/"code")]+[(source/k,target/k) for k in ("operators","originals","plans")]
    for original,link in links:
        if not link.exists():
            link.symlink_to(original,target_is_directory=True)
        ensure(link.resolve(strict=True)==original.resolve(strict=True),"Wrong workspace source")
    build(source,target)


if __name__=="__main__":
    os.umask(0o077)
    base = Path(sys.argv[1]).resolve(strict=True)
    with lock(base/"assessment"/KEY/"measure.lock"):
        revise(base)
