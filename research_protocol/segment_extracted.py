"""Materialize only the V50 reader for cached H boundaries. Never rerun generation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from .assessment import ensure, whole, parts

TOOL = "iter050-segment-reader-v1"
NAME = "iter050-extract120-v1"
RENDER = "generation/study_render.py"
EXTRA = "generation/study_anchor.py"
MODULE = Path(__file__).parent


def adjusted(data):
    src = b"    from .passages import archived_spans\n"
    dst = b"    from .study_anchor import verified_spans as archived_spans\n"
    ensure(data.count(src) == 1, "Unknown direct reader")
    return data.replace(src, dst)


def git(where, *args, **kwargs):
    return subprocess.check_output(["git", *args], cwd=where, text=True, **kwargs).strip()


def clean_reader(root, path):
    runtime = path / ".runtime"
    return (git(path, "status", "--porcelain") in ("", "?? .runtime") and runtime.is_symlink()
            and runtime.resolve(strict=True) == (root/"release-validation/.runtime").resolve(strict=True))


def build(root, original, path):
    from pipeline.io import filehash, read
    from .replication import seal
    from .extract_cache import ID
    from .extract_anchor import DIRECT
    cert = root/"assessment"/ID/"extract-only/final.json"
    code = read(root/"checks"/(NAME+"-code.json"))
    ensure(NAME == DIRECT == code["run_id"] == read(cert)["name"] and
           git(original, "rev-parse", "HEAD") == code["git_head"] and
           not git(original, "status", "--porcelain", "--untracked-files=no"),
           "Wrong direct release")
    source = MODULE/"extract_anchor.py"
    if not path.exists():
        git(root, "clone", "-q", "--no-local", "--single-branch", str(original), str(path))
        (path/RENDER).write_bytes(adjusted((original/RENDER).read_bytes()))
        (path/EXTRA).write_bytes(source.read_bytes())
        git(path, "add", "--", RENDER, EXTRA)
        owner = git(path,"show","-s","--format=%an%x00%ae","HEAD").split("\0")
        ensure(len(owner) == 2 and all(owner), "Missing implementation owner")
        env = os.environ.copy()
        for role in ("AUTHOR","COMMITTER"):
            env["GIT_"+role+"_NAME"], env["GIT_"+role+"_EMAIL"] = owner
        git(path, "commit", "-qm", "Read verified V44 human boundaries for V50 segmentation", env=env)
        (path/".runtime").symlink_to((root/"release-validation/.runtime").resolve(strict=True))
    ensure(git(path, "rev-parse", "HEAD^") == code["git_head"] and
           clean_reader(root, path) and
           set(git(path,"diff","--name-only","HEAD^","HEAD").splitlines()) == {RENDER, EXTRA} and
           (path/RENDER).read_bytes() == adjusted((original/RENDER).read_bytes()) and
           filehash(path/EXTRA) == filehash(source) == read(cert)["resolver"],
           "Unregistered reader change")
    proof = dict(run=NAME, parent=code["git_head"], reader=git(path,"rev-parse","HEAD"),
                 implementation=filehash(Path(__file__)), evidence=filehash(cert),
                 changes={k:filehash(path/k) for k in (RENDER,EXTRA)})
    seal(root/"checks"/(TOOL+".json"),proof)
    print("verified reader", proof["reader"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("step", choices=("prepare","whole","all"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    view = root/"code"/TOOL
    original = root/"code"/NAME
    os.umask(0o077)
    if args.step == "prepare":
        from pipeline.io import lock
        with lock(root/"checks"/(TOOL+".lock")):
            build(root,original,view)
        return
    sys.path.insert(0,str(view.resolve(strict=True)))
    import run
    from pipeline.io import lock
    run.runtime_environment(False)
    work = root/"lab"
    ensure(Path(os.environ["SCIDAT_PARENT_WORKSPACE"]).resolve(strict=True) == work, "Wrong workspace")
    archive, dest = work/"exports"/(NAME+".zip"), root/"assessment"/NAME
    with lock(root/"checks"/(NAME+"-assessment.lock")):
        build(root,original,view)
        settings, inputs = whole(archive,original,dest/"whole")
        if args.step == "all":
            parts(archive,view,work,dest/"segments",settings,inputs)


if __name__ == "__main__":
    main()
