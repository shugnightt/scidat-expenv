"""Run verified batches with the shared request and GPU locks and no adaptive scoring."""
import argparse
import os
from pathlib import Path
import sys
import traceback
from pipeline.io import filehash, lock, read, save
from . import night18_queue as queue, final18_build as build, choices18_retry
from .night18_score import _block, _evaluate
from .replication import seal

ROOT, LAB, BASE = queue.ROOT, queue.LAB, queue.BASE
OUT = ROOT / "assessment/final18-v1"
git, require = queue.git, queue.require
PILOT, BLOCKS = build.PILOT, build.BLOCKS


def check_build(name):
    """Allow a later driver with the same materialized scientific inputs."""
    c = ROOT / "code" / name
    rec = read(ROOT / "checks" / (name+"-code.json"))
    require(rec["run_id"] == name and rec["panel"] == filehash(ROOT/"datasets"/name/"manifest.json")
            and rec["git_head"] == git(c,"rev-parse","HEAD")
            and not git(c,"status","--porcelain","--untracked-files=no")
            and rec["profile"] == filehash(c/"profiles/final.json") == filehash(BASE/"profiles/final.json")
            and rec["pair"] == filehash(c/"prompts/pair.json")
            and rec["policy"] == filehash(c/"generation/night18_quality.py") == filehash(build.POLICY)
            and rec["builder"] == filehash(Path(build.__file__))
            and rec["retry"] == filehash(Path(choices18_retry.__file__)), "Build drift "+name)
    return rec


def verify(name):
    rec = check_build(name)
    parents, rows, official, refs, method, sha = _block(ROOT,name)
    _evaluate(official,rows,refs)
    path = LAB/"runs"/name/"result"
    sessions = sorted((path/"generation/sessions").glob("*.json"))
    reports = [read(f) for f in sessions]
    require(reports and any(t["status"]=="complete" for t in reports) and all(
        t["peak_active_requests"]<=20 and t["peak_open_streams"]<=20 and not
        t["active_requests"] and not t["open_streams"] for t in reports), "Transport invariant")
    result = dict(name=name, build=rec, method=method, sha=sha,
                  assignments=len(parents), usable_before_balance=len(rows)//2,
                  sessions=len(sessions), peak=max(r["peak_active_requests"] for r in reports),
                  streams=max(r["peak_open_streams"] for r in reports),
                  requests=sum(t["attempts_started"] for t in reports))
    if name==PILOT:
        require(result["assignments"] == 4 and len(rows)>=4, "Pilot too small")
    else:
        require(len(parents)==100 and method==read(OUT/(PILOT+".verified.json"))["method"],"Panel drift")
    seal(OUT/(name+".verified.json"),result)
    return result


def verified(name, done):
    try:
        info = verify(name)
        queue.event("verified",run=name,sha=info["sha"],peak=info["peak"],usable=info["usable_before_balance"])
        return True
    except Exception:
        queue.event("verification_failed",run=name)
        traceback.print_exc()
        return False


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--first",type=int,default=1)
    cli.add_argument("--last",type=int,default=11)
    args = cli.parse_args()
    require(os.environ["SCIDAT_PARENT_WORKSPACE"]==str(LAB), "Workspace mismatch")
    if args.pilot:
        print(verify(PILOT))
        return 0
    require(1<=args.first<=args.last<=20, "Out-of-range blocks")
    queue.BLOCKS = BLOCKS[args.first-1:args.last]
    queue.QUEUE = OUT / f"queue-{args.first:02d}-{args.last:02d}"
    queue.QUEUE.mkdir(exist_ok=True)
    queue.LOG = queue.QUEUE/"events.jsonl"
    queue.check_build = check_build
    queue.evaluate = verified
    with lock(OUT/"final-driver.lock"):
        pilot = verify(PILOT)
        panel = ROOT/"checks"/(build.DESIGN+".json")
        manifests = read(panel)["manifests"]
        builds = {name:check_build(name) for name in queue.BLOCKS}
        require(all(manifests[n] == r["panel"] for n,r in builds.items()), "Wrong inputs")
        # A later driver may add reports, never change the generation, metrics or prompts.
        for ref in {r["source"] for r in builds.values()}:
            require(not git(BASE,"diff","--name-only",pilot["build"]["source"],ref,"--","generation",
                      "measurement","pipeline","transforms","prompts","profiles","research_protocol/commission.json",
                      "research_protocol/serial.json","research_protocol/night18_build.py",
                      "research_protocol/replay_build.py","research_protocol/replay_serial.py",
                      "research_protocol/replay_retry.py","research_protocol/replay_quality.py",
                      "research_protocol/materialize.py"),"Pilot and runs differ")
        entry = dict(queue=filehash(Path(__file__)),scheduler=filehash(Path(queue.__file__)),
                     source=git(BASE,"rev-parse","HEAD"), builds=builds, panel=filehash(panel),
                     heldout=filehash(OUT/"protected-v1.json"),
                     plan=filehash(BASE/"research_protocol/final18.md"), pilot=pilot["sha"])
        seal(queue.QUEUE/"plan.json",entry)
        queue.event("plan",runs=list(builds),sha=filehash(queue.QUEUE/"plan.json"))
        if args.run:
            return queue.supervise()
    return 0


if __name__=="__main__":
    sys.exit(main())
