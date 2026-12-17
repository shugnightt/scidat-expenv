"""Resume the sealed replay16 schedule after the V54 coverage stop.

Run from a clean controller checkout. Previously completed runs stay immutable.
Only an audited, scientifically undefined observation may cause a coverage skip.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from generation.records import digest
from pipeline.io import filehash, lock, read
from pipeline.segment_source import check_receipt
from . import replay_queue as q
from .replay_night import Transfer, amend, require


def classify(rows, roster, official):
    expected = {(sid, origin) for sid in roster for origin in ("human", "generated")}
    require(len(roster) == 80 and Counter(roster.values()) == {"ru": 40, "en": 40}
            and len(rows) == 160 and {(r["source_id"], r["origin"]) for r in rows} == expected,
            "Missing or duplicate observations")
    invalid, included = set(), Counter()
    for r in rows:
        sid = r["source_id"]
        require(r["lang"] == roster[sid] and sid == r["pair_id"] and type(r["official"]) is bool,
                "Invalid assignment")
        # Reconstruct engine.measure's ordered reasons from the packed observation.
        # No missing shuffle, failed window or unexplained null can be skipped.
        require({"tts", "perturbation", "shuffle"} <= r.keys() and r["shuffle"] is not None,
                "Missing primary measurement")
        reasons = []
        if r["tts"] is None:
            require(type(r.get("tokens")) is int and 0 < r["tokens"] < 100 and r.get("windows") == 0,
                    "Unverified short document")
            reasons.append("tts:too_short")
        if r["perturbation"] is None:
            reasons.append("perturbation:no_eligible_dictionary_positions")
        if r["status"] == "invalid":
            require(r["origin"] == "generated" and not r["official"] and reasons
                    and r["reason"] == "; ".join(reasons), "Unexpected measurement failure")
            invalid.add(sid)
        else:
            require(r["status"] == "ok" and not reasons and r["reason"] is None,
                    "Unexpected observation status")
        if r["official"]:
            included[sid] += 1
    n = 40 - max(Counter(roster[sid] for sid in invalid).values(), default=0)
    require(n > 0 and not invalid.intersection(included) and all(v == 2 for v in included.values())
            and Counter(roster[sid] for sid in included) == {"ru": n, "en": n}
            and official == [2*n, 2*n], "Unexpected loss after balancing")
    return "partial_coverage" if invalid else "complete"


def verify_archive(root, key):
    name = q.version(key)
    path = root / "lab/exports" / (name + ".zip")
    receipt = read(path.with_suffix(".receipt.json"))
    check_receipt(receipt, name)
    require(path.stat().st_size == receipt["size"] and filehash(path) == receipt["sha256"]
            and read(root / "lab/runs" / name / "receipt.json") == receipt,
            "Changed archive or receipt")
    return receipt["sha256"]


def coverage_stage(root, key):
    path = q.summary(root, key)
    summary = read(path)
    observations = path.with_name("observations.jsonl")
    require(filehash(observations) == summary["observations_sha256"]
            and read(root / "checks" / (q.version(key) + "-delivery.json"))["documents"] == 80,
            "Missing delivery or changed observations")
    roster = read(root / "datasets" / q.replay_input.PANEL / "manifest.json")["documents"]
    rows = [json.loads(line) for line in observations.read_text(encoding="utf-8").splitlines()]
    status = classify(rows, {d["source_id"]: d["lang"] for d in roster}, summary["metrics"]["ALL"]["n"])
    if status == "partial_coverage":
        require(verify_archive(root, key) == summary["input"]["archive_sha256"],
                "Unverified partial archive")
        print(key, status, summary["metrics"]["ALL"]["n"], summary["observations_sha256"], flush=True)
    return status


def verify_parent(root, task):
    old = root / "replay16/batch-v2"
    require(all(filehash(old / k) == v for k, v in task.plan["prior_files"].items()),
            "Parent schedule changed")
    require(not (root / "replay16/batch-v3/plan.json").exists(), "Recovery already launched")


def inspect(root):
    old = root / "replay16/batch-v2"
    prior = {k: filehash(old / k) for k in ("status.json", "plan.json", "handoff.json", "events.tsv")}
    plan, stages = read(old / "plan.json"), read(old / "status.json")["stages"]
    original = amend(read(old / "handoff.json")["stages"])
    require(digest(original) == digest({k: plan[k] for k in original})
            and plan["source"] == "275836739b6f7b4073d66ee37a857d0820860753"
            and plan["manifest"] == filehash(root / "datasets" / q.replay_input.PANEL / "manifest.json")
            and not q.git(q.ROOT, "status", "--porcelain", "--untracked-files=no"), "Plan changed")
    require(set(stages) == set(plan["order"][:15]) and stages["v19"] == "incomplete"
            and {k for k, v in stages.items() if v == "running"} == {"v55", "v35b"}
            and sum(v == "complete" for v in stages.values()) == 12, "Unexpected stop point")
    q.replay_input.verify(root)
    for k in plan["order"]:
        name = q.version(k)
        if k != "v42":
            require(filehash(root / "checks" / (name + "-code.json")) == plan["checkouts"][k],
                    "Checkout pin changed " + k)
        if k not in stages:
            require(not (root / "lab/runs" / name).exists(), "Already started " + k)
        elif stages[k] == "running":
            verify_archive(root, k)
            require(q.generation_done(root / "lab/runs" / name), "Unfinished worker")
        elif stages[k] == "complete":
            stages[k] = coverage_stage(root, k)
    require([k for k, s in stages.items() if s == "partial_coverage"] == ["v54"],
            "Unexpected coverage change")
    plan.update(prior_files=prior, prior_source=plan["source"])
    task = Transfer(plan, stages, {})
    verify_parent(root, task)
    print("verified continuation", Counter(stages.values()), flush=True)
    return task


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--launch", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    with lock(root / "replay16/transition.lock"):
        task = inspect(root)
        if args.launch:
            q.launch(root, takeover=task, recovery=True)
