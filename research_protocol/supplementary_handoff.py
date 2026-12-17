"""Hand over the second group of frozen external panels at an idle checkpoint."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from pipeline.io import filehash, lock, read, save
from . import replay_queue as q
from .replay_night import arguments, process, require
from .replay_pause import pending_after_v7, stop_idle


def verify_idle(pid, start, cwd, args, area):
    proc = Path("/proc") / str(pid)
    require(pid > 1 and pid != os.getpid() and proc.stat().st_uid == os.getuid()
            and process(pid)[0] == start and (proc / "cwd").resolve(strict=True) == cwd
            and arguments(pid) == args and any(p.resolve() == area / "auxiliary-queue.lock"
                                               for p in (proc/"fd").iterdir()),
            "Not the approved auxiliary controller")
    return not (proc/"task"/str(pid)/"children").read_text().strip()


def switch(root, pid, launch):
    area = root / "external/supplementary-17-v1"
    batch = root / "replay16/batch-v3"
    source = area / "code-v2/research_protocol"
    plan = read(area / "plan-aux-v1.json")
    cwd = root / "code/replay16-v10-80-v1"
    impl = q.ROOT / "research_protocol"
    names = plan["order"][3:]
    require(len(names) == 5 and len(set(plan["order"])) == 8
            and all(plan["code"][f] == filehash(source / f)
                    for f in ("supplementary_idle.py", "supplementary_measure.py"))
            and filehash(impl / "supplementary_measure.py") == plan["code"]["supplementary_measure.py"]
            and not q.git(q.ROOT, "status", "--porcelain", "--untracked-files=no")
            and all((area / "runs" / k / "freeze.json").is_file() for k in names),
            "External plan or measurement changed")
    old = ["-B", "-u", str(source / "supplementary_idle.py"), "--root", str(root), *names]
    new = [sys.executable, "-B", "-u", str(impl / "supplementary_idle.py"), "--root", str(root), *names]
    start = process(pid)[0]
    idle = lambda: verify_idle(pid, start, cwd, old, area)
    print("verified group", names, "old controller idle", idle(), flush=True)
    if not launch:
        return
    record = area / "priority-handoff.json"
    hand = read(batch / "pause-request.json")
    require(not record.exists() and hand["pending"] == pending_after_v7(
        read(batch / "plan.json"), read(batch / "status.json")["stages"])
        and hand["plan_sha256"] == filehash(batch / "plan.json"), "Missing pause request")
    env = dict(os.environ, PYTHONPATH=str(cwd))
    # Confirm the existing measurement environment can load the new dispatcher.
    subprocess.run(new[:4] + ["--help"], cwd=cwd, env=env, check=True, stdout=subprocess.DEVNULL)
    def verify():
        require(idle(), "A measurement is active")
    def publish():
        save(record, dict(time=q.now(), old_pid=pid, old_start=start, pid=os.getpid(),
            controller=q.git(q.ROOT, "rev-parse", "HEAD"), panels=names,
            plan_sha256=filehash(area / "plan-aux-v1.json"),
            pause_sha256=filehash(batch / "pause-request.json")))
    # An active measurement always finishes or yields on its own. Never signal it.
    while not idle() or process(pid)[1] != "S":
        time.sleep(2)
    stop_idle(pid, start, verify, publish)
    print("old idle poller retired, continuing the same five panels", flush=True)
    os.chdir(cwd)
    os.execve(sys.executable, new, env)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--pid", type=int, required=True)
    cli.add_argument("--launch", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    with lock(root / "external/supplementary-17-v1/priority-transfer.lock"):
        switch(root, args.pid, args.launch)
