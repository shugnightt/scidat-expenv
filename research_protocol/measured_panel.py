"""Re-register the original detector trials after measured eligibility.

The first sealed trials include every successful generation after the first
language balance. Their files and role assignment are immutable. Recompute
measured balance from complete shifts, verify the combined primary results and
require identical official membership and payloads from all four archives.
"""
import argparse
from collections import Counter
import os
from pathlib import Path

from pipeline.io import filehash, lock, read
from pipeline.segment_source import documents, open_parent
from .paired_panel import NAME as INITIAL, panel as original, ROLES, ARMS
from .assessment import ensure
from .replication import STUDY, PILOT, REFERENCE, CONTROL, FRESH, seal
from .shift_context import STUDY as SHIFTS


NAME = "paired-transfer-measured-260-v1"


def verified(root, initial, samples, ids):
    archives = {}
    for arm, runs in ARMS.items():
        rows = [r for part in samples[arm].values() for r in part]
        for name in runs:
            pilot = name in (REFERENCE, PILOT)
            manifest = read(root / "lab/runs" / name / "result/input/manifest.json")
            sources = {r["source_id"] for r in manifest["documents"]}
            keep = sources - set(initial["inputs"][name]["dropped"]) if pilot else (
                sources if name == CONTROL else ids)
            with open_parent(root / "lab/exports" / (name + ".zip")) as parent:
                ensure(parent.run_id == name and not parent.conditions["synthetic"], "Wrong archive")
                ensure(all(parent.files[k]["sha256"] == h for k, h in initial["inputs"][name]["hashes"].items()),
                       "Changed registered inputs")
                docs = documents(parent)
                actual = {(r["source_id"], int(r["origin"] == "generated")): r["article_sha256"]
                          for r in docs}
                ensure(len(actual) == len(docs) and
                       set(actual) == {(i, label) for i in keep for label in (0, 1)},
                       "Archive cohort differs. Do not validate this detector.")
                expected = {(r["source_id"], r["label"]): r["sha"] for r in rows if r["source_id"] in sources}
                ensure(all(actual[k] == v for k, v in expected.items()), "Detector input differs")
                if name in (PILOT, FRESH):
                    ensure(expected == actual, "Unaccounted target member")
                archives[name] = parent.lineage
    return archives


def panel(root, check_archives=False):
    old, registry = original(root)
    regfile = root / INITIAL / "split.json"
    target = root / NAME
    record = read(root / "checks" / (STUDY + ".json"))
    roles = record["roles"]
    primary = root / SHIFTS / "preview.json"
    combined = root / SHIFTS / "combined.json"
    report = read(primary)
    ensure(read(combined)["preview"] == filehash(primary), "Unverified combined result")
    ensure(report["sources"]["roles"] == registry["source_plan"] and
           report["program"] == filehash(Path(__file__).with_name("shift_context.py")), "Stale E5 report")
    ids = set(report["scopes"]["ALL"]["parents"])
    before = {s for members in registry["roles"].values() for s in members}
    active = {i for i in before if roles[i]["arm"] == "development"} | ids
    ensure(len(ids) == 256 and len(active) == 314 and active < before, "Unexpected replication cohort")
    changes = {i: report["sources"]["losses"][i] for i in sorted(before - active)}
    ensure(Counter(m["role"] for m in changes.values()) == {"train": 1, "internal_test": 1},
           "Unexpected change to held-out roles")
    assignments = {k: [i for i in registry["roles"][k] if i in active] for k in ROLES}
    counts = {k: dict(Counter(roles[i]["lang"] for i in subset)) for k, subset in assignments.items()}
    ensure(counts == {"train": {"ru": 128, "en": 127}, "validation": {"ru": 15, "en": 15},
                      "internal_test": {"ru": 14, "en": 15}}, "Unreviewed detector split")
    samples = {a: {k: [r for r in old[a][k] if r["source_id"] in active] for k in ROLES} for a in ARMS}
    for groups in samples.values():
        for k, group in groups.items():
            ensure([(r["source_id"], r["label"]) for r in group] ==
                   [(i, label) for i in assignments[k] for label in (0, 1)], "Missing member or changed order")
    config = dict(registry, roles=assignments, counts=counts, original=filehash(regfile),
                  lost=changes, preview=filehash(primary), primary_check=filehash(combined),
                  code=filehash(Path(__file__)))
    seal(target / "split.json", config)
    if check_archives:
        official = root / SHIFTS / "official.json"
        ensure(read(official)["preview"] == filehash(primary), "Official check missing")
        archives = verified(root, registry, samples, ids)
        seal(target / "archive-check.json", dict(split=filehash(target / "split.json"),
                                                 archives=archives, eligibility=filehash(official)))
    print("verified measured panel", counts, "archives", check_archives, flush=True)
    return samples, config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archives", action="store_true")
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base / "checks/paired-panel.lock"):
        panel(base, args.archives)
