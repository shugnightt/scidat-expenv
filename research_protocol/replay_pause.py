"""Close replay16 admissions at V7, leaving V46/V7 workers and their data intact.

The running controller does not reload files. Only replace the identified sleeping
dispatcher, under a separate handoff lock. No process group or child is signalled.
Use a fresh controller checkout, with PYTHONPATH unset.
"""
import argparse
import os
from pathlib import Path
import signal
import time

from pipeline.io import filehash, lock, read, save
from . import replay_queue as q
from .replay_night import Inherited, Transfer, arguments, inspect_workers, process, require

FINAL = {"complete", "incomplete", "partial_coverage", "missing_parent"}


def pending_after_v7(plan, stages):
    order = plan["order"]
    require(len(order) == len(set(order)) == 50 and order[25:28] == ["v46", "v07", "v47"]
            and set(order[:27]) == set(stages) and stages["v19"] == "incomplete"
            and stages["v45"] == stages["v54"] == "partial_coverage"
            and all(stages[k] in FINAL for k in order[:25]), "Not the approved V7 boundary")
    return order[27:]


def check_transfer(root, task):
    b = root / "replay16/batch-v3"
    hand = read(b / "pause-request.json")
    require(not (b / "paused.json").exists() and hand["pid"] == os.getpid()
            and hand["plan_sha256"] == filehash(b / "plan.json")
            and hand["status_sha256"] == filehash(b / "status.json")
            and hand["pending"] == pending_after_v7(task.plan, task.stages)
            and read(b / "status.json")["stages"] == task.stages
            and read(b / "plan.json") == task.plan and hand["workers"].keys() == task.jobs.keys()
            and set(task.jobs) == {k for k, v in task.stages.items() if v == "running"},
            "Unverified pause handoff")


def seal_pause(root, stages, done):
    b = root / "replay16/batch-v3"
    hand = read(b / "pause-request.json")
    pending = pending_after_v7(read(b / "plan.json"), stages)
    require(set(stages.values()) <= FINAL and read(b / "status.json")["stages"] == stages
            and hand["pending"] == pending and filehash(b / "plan.json") == hand["plan_sha256"]
            and all(not (root / "lab/runs" / q.version(k)).exists() for k in pending),
            "Queue boundary changed")
    result = read(root / "assessment/replay-analysis-16-v1/latest.json")
    require(tuple(result["names"]) == done, "Final analysis not synchronized")
    save(b / "paused.json", dict(state="paused", time=q.now(), pending=pending,
         snapshot=result["snapshot"], plan_sha256=hand["plan_sha256"],
         status_sha256=filehash(b / "status.json")))


def identify(root, pid):
    proc = Path("/proc") / str(pid)
    area = root / "replay16"
    require(pid > 1 and pid != os.getpid() and proc.stat().st_uid == os.getuid()
            and (proc / "cwd").resolve(strict=True) == area / "dispatch-d"
            and arguments(pid) == ["-B", "-u", "-m", "research_protocol.replay_checkpoint",
                                   str(root), "--launch"]
            and {area / "queue.lock", area / "transition.lock"} <=
                {p.resolve() for p in (proc/"fd").iterdir()}, "Not the checkpoint dispatcher")
    return process(pid)[0]


def stop_idle(pid, start, verify, publish):
    """Prefer a pidfd. On older Python builds check Linux start ticks before each signal."""
    require(pid > 1 and pid != os.getpid() and start is not None, "Missing controller")
    fd = (os.pidfd_open(pid) if callable(getattr(os, "pidfd_open", None))
          and callable(getattr(signal, "pidfd_send_signal", None)) else None)
    try:
        def send(sig):
            require(process(pid)[0] == start, "Controller identity changed")
            if fd is None:
                os.kill(pid, sig)
            else:
                signal.pidfd_send_signal(fd, sig)
        require(process(pid)[:2] == (start, "S"), "Not asleep")
        verify()
        send(signal.SIGSTOP)
        try:
            for _ in range(100):
                if process(pid)[:2] == (start, "T"):
                    break
                time.sleep(.01)
            require(process(pid)[:2] == (start, "T"), "Not quiescent")
            verify()
            publish()
            send(signal.SIGTERM)
        finally:
            if process(pid)[0] == start:
                send(signal.SIGCONT)
    finally:
        if fd is not None:
            os.close(fd)
    for _ in range(200):
        seen, state, _ = process(pid)
        if seen != start or state == "Z":
            return
        time.sleep(.02)
    raise RuntimeError("Old controller did not exit")


def handoff(root, pid, launch):
    area = root / "replay16"
    b = area / "batch-v3"
    plan = read(b / "plan.json")
    stages = read(b / "status.json")["stages"]
    pending = pending_after_v7(plan, stages)
    require(not (b / "pause-request.json").exists() and not (b / "paused.json").exists()
            and set(stages.values()) <= FINAL | {"running"}
            and all(not (root / "lab/runs" / q.version(k)).exists() for k in pending)
            and plan["manifest"] == filehash(root / "datasets" / q.replay_input.PANEL / "manifest.json")
            and not q.git(q.ROOT, "status", "--porcelain", "--untracked-files=no"),
            "Wait for a stable, registered batch")
    q.replay_input.verify(root)
    start = identify(root, pid)
    live = {k:v for k,v in stages.items() if v == "running"}
    workers = inspect_workers(root, pid, live)
    for k in workers:
        require(filehash(root / "checks" / (q.version(k)+"-code.json")) == plan["checkouts"][k],
                "Worker checkout receipt changed")
        q.check_checkout(root, k)
    print("verified", workers, "hold", len(pending), pending[0], flush=True)
    if not launch:
        return

    def verify():
        require(identify(root, pid) == start and read(b / "plan.json") == plan
                and read(b / "status.json")["stages"] == stages
                and inspect_workers(root, pid, live) == workers, "Worker set changed")

    def publish():
        save(b / "pause-request.json", dict(pid=os.getpid(), old_pid=pid, old_start=start,
             controller=q.git(q.ROOT, "rev-parse", "HEAD"), time=q.now(), workers=workers,
             stages=stages, pending=pending, plan_sha256=filehash(b / "plan.json"),
             status_sha256=filehash(b / "status.json")))

    stop_idle(pid, start, verify, publish)
    task = Transfer(plan, stages, {k:Inherited(root/"lab/runs"/q.version(k), **p)
                                    for k,p in workers.items()})
    with lock(area / "transition.lock"):
        q.record_event(b, "queue", "admissions_closed_after_v07")
        q.launch(root, recovery=True, takeover=task, drain=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--pid", type=int, required=True)
    cli.add_argument("--launch", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    with lock(root / "replay16/drain.lock"):
        handoff(root, args.pid, args.launch)
