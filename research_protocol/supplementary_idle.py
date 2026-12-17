"""Use idle GPU time during replay16 generation. Never start, stop or modify the replay."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from pipeline.io import hexdigest, identifier, lock, read
from research_reproduction import benchmark, experiment
from measurement import engine
if __package__:
    from . import supplementary_measure as runner
else:
    import supplementary_measure as runner


_FINAL_STAGES = {"complete", "partial_coverage", "incomplete", "missing_parent"}


def _paused_window(batch, marker, status_bytes, stages):
    """Only a sealed, drained replay may release its GPU with jobs still pending."""
    if not set(stages.values()) <= _FINAL_STAGES:
        return False
    try:
        pause = read(marker)
        plan_bytes = (batch / "plan.json").read_bytes()
        if (not isinstance(pause, dict) or pause.get("state") != "paused"
                or pause.get("status_sha256") != hexdigest(status_bytes)
                or pause.get("plan_sha256") != hexdigest(plan_bytes)):
            return False
        plan = json.loads(plan_bytes)
    except (OSError, ValueError):
        return False
    order = plan.get("order") if isinstance(plan, dict) else None
    if (not isinstance(order, list) or not all(isinstance(k, str) and k for k in order)
            or len(order) != len(set(order)) or not set(stages) <= set(order)):
        return False
    pending = [k for k in order if k not in stages]
    return bool(pending) and pause.get("pending") == pending


def generation_window(root):
    """Fail closed. Yield with twenty full articles of headroom before the GPU handover."""
    batch = root / "replay16/batch-v3"
    status_bytes = (batch / "status.json").read_bytes()
    stages = json.loads(status_bytes)["stages"]
    if "stopped" in stages.values():
        raise RuntimeError("Dispatch has stopped, inspect the replay before resuming")
    if shutil.disk_usage(root).free < 40 * 1024**3:
        raise RuntimeError("Space reserved for main replay")
    marker = batch / "paused.json"
    if marker.exists():
        return _paused_window(batch, marker, status_bytes, stages)
    active = [k for k, v in stages.items() if v in ("running", "preparing", "assessing", "auditing", "anchor")]
    if not active:
        return (set(stages) == set(read(batch / "plan.json")["order"])
                and set(stages.values()) <= _FINAL_STAGES)
    if len(active) != 1 or stages[active[0]] != "running":
        return False
    folder = root / "lab/runs" / ("replay16-" + identifier(active[0]) + "-80-v1")
    log = folder / "progress.log"
    if not log.is_file() or time.time() - log.stat().st_mtime > 180 or (folder / "result/cohort.json").exists():
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 8192))
        lines = stream.read().splitlines()
    try:
        last = json.loads(lines[-1])
    except (IndexError, ValueError):
        return False
    return (last["stage"] == "generation" and last["status"] == "running"
            and last["total"] == 80 and 0 <= last["done"] < 60
            and 0 < last["counters"].get("active_requests", 0) <= 20)


class YieldToReplay(Exception):
    pass


def prefill(run, cfg, manifest, available):
    """Warm the stock engine's per-document cache. Only the stock benchmark emits shards."""
    slug = manifest["dataset"]
    dest = run / "datasets" / slug
    last_check = last_report = 0.0

    def progress(stage, done, total, **details):
        nonlocal last_check, last_report
        now = time.monotonic()
        if now - last_check >= 1:
            if not available():
                raise YieldToReplay
            last_check = now
        if now - last_report >= 30:
            experiment.progress(run, stage, "auxiliary_checkpoint", dataset=slug, done=done, total=total)
            last_report = now

    if not available():
        return False
    try:
        records = engine.measure(benchmark._observations(dest, manifest), dest, cfg, progress=progress,
                                 synthetic=cfg["backend"] == "synthetic", metrics=runner.FINAL)
    except YieldToReplay:
        experiment.progress(run, "auxiliary", "yielded", dataset=slug)
        return False
    if len(records) != len(manifest["documents"]) or any(
            row["measurement_signature"] != runner.V10_SIGNATURE for row in records):
        raise ValueError("Incomplete cache or method mismatch")
    return available()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("panels", nargs="+")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    area = root / "external" / runner.SCOPE
    anchor = root / "lab/runs/replay16-v10-80-v1/result"
    shared = Path.home() / ".scidat-replay16-gpu.lock"
    names = [identifier(p) for p in args.panels]
    if len(set(names)) != len(names) or not all(k.startswith(runner.SCOPE + "-") for k in names):
        raise ValueError("Only unique registered auxiliary panels are allowed")
    if args.worker:
        name, = names
        if not generation_window(root):
            return 75
        return runner.execute(area / "runs" / name, anchor, shared,
                              prefill=lambda *a: prefill(*a, lambda: generation_window(root)))
    with lock(area / "auxiliary-queue.lock"):
        for name in names:
            runner.frozen(area / "runs" / name, anchor)
        for name in names:
            # One subprocess per slice frees CUDA and CPU pools on each yield.
            waiting = time.monotonic()
            while time.monotonic() - waiting < 12 * 3600:
                if generation_window(root):
                    print("start", name, time.strftime("%FT%TZ", time.gmtime()), flush=True)
                    status = subprocess.call([sys.executable, "-B", "-u", __file__,
                                              "--root", str(root), "--worker", name])
                    if status == 0:
                        print("verified release", name, flush=True)
                        break
                    if status != 75:
                        raise RuntimeError(f"Auxiliary worker failed: {name}, status {status}")
                    print("yielded", name, flush=True)
                    waiting = time.monotonic()
                time.sleep(30)
            else:
                raise RuntimeError("No generation window for twelve hours")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
