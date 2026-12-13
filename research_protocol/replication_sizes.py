"""Reference sensitivity at larger sizes, retaining the registered 500+500 estimates as primary."""
import argparse
import os
from pathlib import Path

from pipeline.io import filehash, lock, read
from . import uncertainty
from .compare_registry import TRACKS
from .panel import ensure
from .replication import seal


def study(root, names, sizes):
    for slug in names:
        folder = root/"assessment/external"/slug
        data = folder/"observations.jsonl"
        if not (folder/"summary.json").is_file() and not (folder/"primary.json").is_file():
            print("await registration",slug,flush=True)
            continue
        base = root/"assessment/uncertainty"/("replication-size-"+slug+"-v1")
        with lock(base/".lock"):
            signature = filehash(data)
            seal(base/"spec.json",dict(track=slug,input_sha256=signature, code=filehash(Path(__file__)),
                 calculation=filehash(Path(uncertainty.__file__)), n_per_label=500, repeats=1000))
            for size in sizes:
                dest = base/slug/str(size)
                if not (dest/"summary.json").is_file():
                    uncertainty.match_external(root,slug,size,base)
                outcome = read(dest/"summary.json")
                ensure(outcome["input_sha256"]==signature and outcome["n"]==size and
                       outcome["benchmark"]==slug and filehash(dest/"draws.npz")==outcome["draws_sha256"],
                       "Reference draw identity")
                print("verified",slug,size,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--tracks",nargs="+",choices=TRACKS,default=TRACKS)
    parser.add_argument("--sizes",nargs="+",type=int,default=[130,260])
    args = parser.parse_args()
    ensure(all(1<n<500 and n not in (30,60) for n in args.sizes),"Use the pilot registry at 30 and 60")
    os.umask(0o077)
    study(args.root.resolve(strict=True),args.tracks,args.sizes)
