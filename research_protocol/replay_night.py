"""Transfer only the replay16 dispatcher. Never signal a generator or a process group.

The original dispatcher has no reload operation. Its children have independent
log files and locks. Accept only a stable interval with one or two running
run.py processes, no report reconciliation or other children. Keep batch-v1
intact and record ownership of the inherited workers for an offline restart.
"""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import signal
import time

from generation.records import digest
from pipeline.io import filehash, lock, read, save
from . import replay_queue as q, replay_support, replay_preflight
from .replay_middle import REVISED


def require(ok, message):
    if not ok:
        raise ValueError(message)


def amend(stages):
    """Keep the original prefix, including the failed V19. Do not retry it."""
    previous = q.registration()
    prefix = q.ORDER[:len(stages)]
    mapping = {original: key for key, original in REVISED.items()}
    require(set(prefix) == set(stages) and stages.get("v19") == "incomplete"
            and not (set(mapping) - {"v19"}) & set(prefix), "Unexpected batch prefix")
    order = [*prefix, "v19b", *(mapping.get(k, k) for k in q.ORDER[len(prefix):])]
    require(len(order) == len(set(order)) == len(q.ORDER) + 1, "Duplicate branch")
    return dict(order=order, conditions={k:digest(q.pair_for(k)) for k in order},
                input=previous["input"], replaces=mapping,
                aliases={k:mapping.get(v, v) for k,v in previous["aliases"].items()},
                combinations={k:[mapping.get(x, x) for x in pair]
                              for k,pair in previous["combinations"].items()})


def validate(root):
    folder = replay_support.validate(root)
    require(not q.git(q.ROOT, "status", "--porcelain", "--untracked-files=no"), "Dirty checkout")
    require(shutil.disk_usage(root).free >= q.DISK_FLOOR, "Insufficient disk reserve")
    require((root / "replay16/v42.log").is_file(), "Missing anchor")
    stages = read(folder / "status.json")["stages"]
    plan = amend(stages)
    plan["parent"] = filehash(folder / "plan.json")
    plan["source"] = q.git(q.ROOT, "rev-parse", "HEAD")
    plan["manifest"] = read(folder / "plan.json")["manifest"]
    plan["checkouts"] = {}
    for key in plan["order"]:
        name = q.version(key)
        if key not in stages:
            require(not (root / "lab/runs" / name).exists(), "Already started " + key)
        if stages.get(key) == "complete":
            require((root / "checks" / (name+"-delivery.json")).is_file()
                    and q.summary(root, key).is_file(), "Missing delivery " + key)
        # The first anchor was prepared outside the loop. Never run it again.
        if key == "v42":
            require(stages[key] == "complete", "Anchor not verified")
            continue
        path = q.check_checkout(root, key)
        require(all((path / x).exists() for x in (".runtime", ".env")), "Missing runtime " + key)
        pair = read(path / "prompts/pair.json")
        if key in q._NEED:
            from .replay_context import _path
            require(pair["context_sha256"] == filehash(_path(root, key)), "Stale context " + key)
        plan["checkouts"][key] = filehash(root / "checks" / (name + "-code.json"))
    plan["preflight"] = replay_preflight.check(root)
    print("verified", len(plan["checkouts"]), "checkouts", plan["preflight"], flush=True)
    return plan


def process(pid):
    # PID + Linux start ticks identify a process even when a number is reused.
    proc = Path("/proc") / str(pid)
    try:
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19]), fields[0], int(fields[1])
    except (FileNotFoundError, ProcessLookupError):
        return None, None, None


def arguments(pid):
    return (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().rstrip("\0").split("\0")[1:]


def identify(root, pid):
    proc = Path("/proc") / str(pid)
    require(pid > 1 and pid != os.getpid() and proc.stat().st_uid == os.getuid()
            and (proc / "cwd").resolve(strict=True) == root / "replay16/engine"
            and arguments(pid) == ["-B", "-u", "-m", "research_protocol.replay_queue", str(root)]
            and any(p.resolve() == root / "replay16/queue.lock" for p in (proc/"fd").iterdir()),
            "Not the original replay16 dispatcher")
    return process(pid)[0]


def inspect_workers(root, pid, stages):
    require(set(stages.values()) <= {"running", "complete", "incomplete"}, "Wait for audit")
    running = {k for k, s in stages.items() if s == "running"}
    children = (Path(f"/proc/{pid}/task/{pid}/children")).read_text().split()
    require(1 <= len(running) == len(children) <= 2, "Wait for a stable worker set")
    workers = {}
    for child in map(int, children):
        start, state, parent = process(child)
        args = arguments(child)
        require(parent == pid and state not in (None, "Z", "T") and "--run" in args, "Unexpected child")
        name = args[args.index("--run")+1]
        key, = [k for k in running if q.version(k) == name]
        require(key not in workers and
                Path(f"/proc/{child}/cwd").resolve(strict=True) == root / "code" / name and
                args == ["-B", "-u", "run.py", "start", "--dataset",
                         str(root / "datasets" / q.replay_input.PANEL), "--workspace",
                         str(root / "lab"), "--run", name, "--config", "profiles/final.json",
                         "--foreground"], "Unknown child command")
        workers[key] = dict(pid=child, start=start)
    require(workers.keys() == running, "Worker identity mismatch")
    return workers


@dataclass
class Inherited:
    directory: Path
    pid: int
    start: int
    returncode: int | None = None

    def poll(self):
        start, state, _ = process(self.pid)
        if self.start == start and state != "Z":
            return None
        self.returncode = 0 if (self.directory / "receipt.json").is_file() else 1
        return self.returncode


@dataclass
class Transfer:
    plan: dict
    stages: dict
    jobs: dict


def transfer(root, pid, plan):
    folder = root / "replay16"
    work = folder / "batch-v2"
    old = folder / "batch-v1/status.json"
    require(not work.exists(), "Use existing handoff records for recovery")
    stages = read(old)["stages"]
    require(amend(stages)["order"] == plan["order"], "Batch advanced, repeat preflight")
    start = identify(root, pid)
    workers = inspect_workers(root, pid, stages)
    # No signals to process groups. Freeze the control loop briefly and check
    # that it did not schedule or collect anything between inspection and stop.
    require(start is not None and process(pid)[:2] == (start, "S"), "Not asleep")
    os.kill(pid, signal.SIGSTOP)
    try:
        for _ in range(100):
            if process(pid)[:2] == (start, "T"):
                break
            time.sleep(.01)
        require(process(pid)[:2] == (start, "T") and identify(root, pid) == start and
                stages == read(old)["stages"] and inspect_workers(root, pid, stages) == workers,
                "Schedule changed during handoff")
        work.mkdir()
        save(work / "plan.json", plan)
        save(work / "handoff.json", dict(old_pid=pid, old_start=start, time=q.now(),
             new_pid=os.getpid(), workers=workers, stages=stages, parent_status=filehash(old)))
        # Old dispatcher has no live work of its own. SIGCONT below lets the
        # pending termination run. Any failure before this point resumes v1.
        os.kill(pid, signal.SIGTERM)
    finally:
        if process(pid)[0] == start:
            os.kill(pid, signal.SIGCONT)
    for _ in range(100):
        current, state, _ = process(pid)
        if current != start or state == "Z":
            break
        time.sleep(.02)
    else:
        raise RuntimeError("Dispatcher did not exit, no new launches")
    q.record_event(work, "queue", "inherited " + ",".join(workers))
    return Transfer(plan, stages, {k:Inherited(root / "lab/runs" / q.version(k), **p)
                                    for k,p in workers.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--takeover", type=int)
    cli.add_argument("--inspect", type=int)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    with lock(root / "replay16/transition.lock"):
        plan = validate(root)
        if args.inspect is not None:
            stages = read(root / "replay16/batch-v1/status.json")["stages"]
            print("dispatcher", identify(root, args.inspect), inspect_workers(root, args.inspect, stages))
            return
        if args.takeover is not None:
            task = transfer(root, args.takeover, plan)
            q.launch(root, takeover=task)


if __name__ == "__main__":
    main()
