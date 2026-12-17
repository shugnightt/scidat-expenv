"""One-time batch-v3 recovery after V45. Never relaunch either archived worker."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil

from pipeline.io import filehash, lock, read, save
from . import replay_queue as q
from .replay_continue import coverage_stage, verify_archive
from .replay_night import Transfer, require


# Prefixes pin this particular interruption. Store full hashes in the recovery receipt.
PINS = {"plan.json": "73340d99352f48e04730d36f",
        "status.json": "930df9b4c7d1f911248915c3",
        "events.tsv": "dc50c0160b80a317d629fdcb"}


def check_stages(order, stages):
    require(len(order) == len(set(order)) == 50 and set(stages) == set(order[:25])
            and order[23:26] == ["v45", "v06", "v46"]
            and stages.get("v19") == "incomplete" and stages.get("v54") == "partial_coverage"
            and stages.get("v45") == "auditing" and stages.get("v06") == "running"
            and Counter(stages.values())["complete"] == 21, "Unexpected stop point")


def inspect(root, *, record=False):
    """Called under both transition and queue locks, even in read-only mode."""
    folder = root / "replay16/batch-v3"
    hashes = {k: filehash(folder / k) for k in PINS}
    for k, prefix in PINS.items():
        require(hashes[k].startswith(prefix), "Unexpected checkpoint " + k)
    plan, stages = read(folder / "plan.json"), read(folder / "status.json")["stages"]
    check_stages(plan["order"], stages)
    require(plan["source"] == "57f83eff6a345e605072ff24c87478040dd6f315"
            and plan["manifest"] == filehash(root / "datasets" / q.replay_input.PANEL / "manifest.json")
            and not q.git(q.ROOT, "status", "--porcelain", "--untracked-files=no"), "Plan changed")
    q.replay_input.verify(root)
    archives = {}
    for key in plan["order"]:
        name = q.version(key)
        run = root / "lab/runs" / name
        if key != "v42":
            require(filehash(root / "checks" / (name + "-code.json")) == plan["checkouts"][key],
                    "Changed checkout receipt " + key)
        if key not in stages:
            require(not run.exists(), "Already launched " + key)
            q.check_checkout(root, key)
        elif key in ("v45", "v06"):
            q.check_checkout(root, key)
            archives[key] = verify_archive(root, key)
            require(q.generation_done(run), "Missing complete cohort " + key)
        if stages.get(key) in ("complete", "partial_coverage", "auditing"):
            expected = "partial_coverage" if key == "v45" else stages[key]
            require(coverage_stage(root, key) == expected, "Coverage drift " + key)
    require(hashes == {k: filehash(folder / k) for k in PINS}, "Checkpoint changed")
    if record:
        dest = folder / "pre-v45-recovery"
        dest.mkdir(exist_ok=False)
        for k in PINS:
            shutil.copyfile(folder / k, dest / k)
            require(filehash(dest / k) == hashes[k], "Checkpoint copy mismatch")
        save(dest / "recovery.json", dict(controller=q.git(q.ROOT, "rev-parse", "HEAD"),
                                          time=q.now(), inputs=hashes, archives=archives))
    print("verified archived V45 and V6, next V46", flush=True)
    return Transfer(plan, stages, {})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--launch", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    with lock(root / "replay16/transition.lock"):
        if args.launch:
            q.launch(root, recovery=True, resume_v3=True)
        else:
            with lock(root / "replay16/queue.lock"):
                inspect(root)
