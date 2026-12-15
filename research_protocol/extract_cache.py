"""Independently join the original preliminary audit and both verified archive lineages."""
import argparse
import os
from pathlib import Path

from generation.records import digest
from pipeline.io import filehash, lock, read
from pipeline.segment_source import open_parent
from . import extract_anchor as anchor
from . import extract_audit as original
from .extract_plan import EXTRACT, TASK
from .replication import seal, ensure

ID = "extracted-50-cached-v1"


def audit(root, mode, archived):
    name = EXTRACT[mode]
    ensure(archived and TASK == anchor.BASE and name in (anchor.INHERIT, anchor.DIRECT), "Wrong release")
    preliminary = root/"assessment"/original.ID/mode/"preliminary.json"
    before = original.audit(root, mode, False)
    ensure(read(preliminary) == before, "Preliminary responses, program or inputs changed")
    path = root/"lab/exports"
    pin = read(root/"checks"/(name+"-preflight.json"))
    sources = pin["control_files"]["addresses"]
    local = root/"lab/runs"/name/"result"
    with open_parent(path/(name+".zip")) as package, open_parent(path/(TASK+".zip")) as base:
        ensure(package.run_id == name and not package.conditions["synthetic"] and
               all(filehash(local/k) == package.files[k]["sha256"] for k in
                   ("cohort.json","conditions.json","input/manifest.json","generation/snapshot.json"))
               and all(filehash(local/k) == v["sha256"] for k,v in package.files.items()
                       if k.startswith("generation/documents/")), "Release record drift")
        spans = anchor.validate_links(package, base)
        joined = {sid:digest(spans[r["sha256"]]) for sid,r in sources.items()}
        ensure(len(spans) == len(sources) == 120 and
               joined == {sid:r["bounds"] for sid,r in sources.items()}, "V42/V44 boundary drift")
        if name == anchor.DIRECT:
            links = package.json("provenance/source-comparison.json")["parents"]
            ensure(links[anchor.FIRST] == pin["control_files"]["anchor"], "Anchor mismatch")
        return dict(before, archive=package.lineage, cache=base.lineage, bounds=digest(joined),
                    receipt=filehash(preliminary), resolver=filehash(Path(anchor.__file__)),
                    verifier=filehash(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=tuple(EXTRACT))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    target = root/"assessment"/ID/args.mode
    os.umask(0o077)
    with lock(target/".lock"):
        data = audit(root, args.mode, True)
        seal(target/"final.json", data)
        print(data["name"], data["attempts"], data["lost"], data["identical"], data["bounds"], flush=True)


if __name__ == "__main__":
    main()
