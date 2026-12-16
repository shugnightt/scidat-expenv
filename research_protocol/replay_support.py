"""Optional replay helpers. Neither submits nor restarts generation requests."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import time
import traceback

from generation.records import digest
from pipeline.io import filehash, lock, read, save
from . import replay_input
from .replay_build import ROOT, git, prepare
from .replay_catalog import version
from .replay_context import _NEED
from .replay_queue import DISK_FLOOR, ORDER, registration


def validate(root):
    folder = root / "replay16/batch-v1"
    plan = read(folder / "plan.json")
    if (digest({k:plan[k] for k in registration()}) != digest(registration())
            or plan["manifest"] != filehash(root / "datasets" / replay_input.PANEL / "manifest.json")):
        raise ValueError("The fixed plan changed")
    replay_input.verify(root)
    return folder


def prebuild(root, dependent=False):
    """Prepare future checkouts well before their turn. Never touch a started checkout."""
    folder = validate(root)
    record = folder / ("context-build.json" if dependent else "source-build.json")
    with lock(folder / "build.lock"):
        info = dict(commit=git(ROOT, "rev-parse", "HEAD"), plan=filehash(folder / "plan.json"),
                    copies={})
        if record.exists():
            prior = read(record)
            if any(info[k] != prior[k] for k in ("commit","plan")):
                raise ValueError("Incompatible build pass")
            info = prior
        for i, key in enumerate(ORDER):
            if i < 3 or (key in _NEED) != dependent:
                continue
            name = version(key)
            stages = read(folder / "status.json")["stages"]
            done = {version(k) for k,v in stages.items() if v == "complete"}
            if (key in stages or ORDER[i-1] in stages or (root / "code" / name).exists()
                    or set(_NEED.get(key, ())) - done):
                continue
            if shutil.disk_usage(root).free < DISK_FLOOR + 1024**3:
                raise RuntimeError("Not enough space for optional builds")
            prepare(root, key)
            code = read(root / "checks" / (name + "-code.json"))
            if code["source"] != info["commit"]:
                raise ValueError("Source changed during build")
            info["copies"][key] = code["git_head"]
            save(record, info)
            print("prepared", key, len(info["copies"]), flush=True)
        return info


def refresh(root):
    from . import replay_report, replay_stability
    location = root / "assessment/replay-analysis-16-v1"
    snapshot = read(location / "latest.json")["snapshot"]
    replay_report.launch(root)
    if "replay16-v42-80-v1" in read(location / "latest.json")["names"]:
        replay_stability.launch(root)
    print("published", datetime.now(timezone.utc).isoformat(), snapshot, flush=True)
    return snapshot


def follow(root, pid, *, reports_only=False):
    """Exit with the independent queue. Actual report builds only on new snapshots."""
    if pid < 2:
        raise ValueError("Missing scheduler PID")
    folder = validate(root)
    point = root / "assessment/replay-analysis-16-v1/latest.json"
    previous, built = None, reports_only
    with lock(folder / "supplement.lock"):
        while True:
            try:
                os.kill(pid, 0)
                running = True
            except ProcessLookupError:
                running = False
            if point.is_file():
                current = read(point)
                if current["snapshot"] != previous:
                    previous = refresh(root)
                if not built and all(version(k) in current["names"] for k in ("v42","v44")):
                    try:
                        prebuild(root, dependent=True)
                    except Exception:
                        traceback.print_exc()
                    built = True
            if not running:
                return
            time.sleep(30)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=("prebuild", "refresh", "follow", "reports"))
    cli.add_argument("--pid", type=int, default=0)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    os.environ["SCIDAT_PARENT_WORKSPACE"] = str(root / "lab")
    if args.action in ("follow", "reports"):
        follow(root, args.pid, reports_only=args.action == "reports")
    elif args.action == "refresh":
        refresh(root)
    else:
        prebuild(root)
