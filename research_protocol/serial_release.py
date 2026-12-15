"""Preserve the initial V57 ZIP and publish a strict superset with verified turn evidence."""
import argparse
import os
from pathlib import Path
import zipfile

from pipeline.archive import build, verify
from pipeline.io import filehash, lock, read, save
from pipeline.segment_source import open_parent
from .replication import ensure
from .serial import NAME

DEST = "serial-evidence-57-v1"


def check_files(original, current, extra):
    ensure(extra and not extra.keys() & original.keys(), "Not an evidence-only supplement")
    ensure(current == {**original, **extra}, "Changed archive content")


def certified(root, name):
    ensure(name == NAME, "Only registered V57 is supported")
    folder = root/"lab/exports"/DEST
    path = folder/(NAME+".zip")
    with open_parent(root/"lab/exports"/(NAME+".zip")) as before, open_parent(path) as after:
        link = read(folder/"binding.json")
        ensure(link["original"] == before.lineage and link["expanded"] == after.lineage and
               before.run_id == after.run_id == NAME, "Release identity")
        check_files(before.files, after.files, link["added"])
    return path


def supplement(root):
    from .serial_audit import audit
    from .serial_render import verify_delivery
    from pipeline.io import hexdigest
    record = read(root/"assessment/serial-57-v1/final.json")
    ensure(audit(root, True) == record, "Historical audit changed")
    result = root/"lab/runs"/NAME/"result"
    folder = root/"lab/exports"/DEST
    extra = {}
    for sid in record["answers"]:
        stem = "generation/documents/"+hexdigest(sid.encode())+"/opening/"
        for file in (result/stem).glob("*.json"):
            path = stem+file.name
            extra[path] = dict(path=path, size=file.stat().st_size, sha256=filehash(file))
    folder.mkdir()
    with open_parent(root/"lab/exports"/(NAME+".zip")) as old:
        ensure(old.lineage == record["archive"], "Wrong source")
        new = build(result, NAME, folder)
        with zipfile.ZipFile(new) as z:
            files = {f["path"]: f for f in verify(z)["files"]}
            check_files(old.files, files, extra)
        save(new.with_suffix(".receipt.json"), dict(boundary="verified_archive_ready",
             run_id=NAME, size=new.stat().st_size, sha256=filehash(new)))
        with open_parent(new) as full:
            for article in full.json("cohort.json"):
                if article["status"] == "ok":
                    verify_delivery(full, article)
            save(folder/"binding.json", dict(original=old.lineage, expanded=full.lineage,
                 added=extra, code=filehash(Path(__file__))))
    print("verified opening files",len(extra),filehash(certified(root, NAME)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root = parser.parse_args().root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"checks"/(NAME+"-assessment.lock")):
        supplement(root)
