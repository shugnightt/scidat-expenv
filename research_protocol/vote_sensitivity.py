"""Sensitivity analysis for structurally incomplete reviews.

No new model calls, no replacement of the strict rubric or missing quotes.
Parse the three categorical verdicts directly, then reconstruct document-level
comparisons using both orientations and the original source assignments.
"""
import json
from pathlib import Path
import os
import sys
from collections import Counter

from pipeline.io import filehash, lock, read
from .cross_order import ID, ARMS, contrast, prepare
from .purpose_reader import STUDY, SCHEMA, history
from .purpose_outcomes import unique
from .replication import seal, ensure


def verdict(raw, schema, flip):
    text = raw.strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("\n```"):
        text = text.split("\n", 1)[1][:-4].strip()
    try:
        row = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return None
    if not isinstance(row, dict):
        return None
    if not all(row.get(k) in schema[k].split("|") for k in ("topic", "purpose", "evidence_gap")):
        return None
    same = row["topic"] == "same"
    gap = row["evidence_gap"]
    return dict(vote=True, same=same, together=same and row["purpose"]=="compatible",
                gap_g=gap in ("both", "A_only" if flip else "B_only"),
                gap_h=gap in ("both", "B_only" if flip else "A_only"), gap_unclear=gap=="unclear",
                missing=sorted(set(schema)-row.keys()), extra=len(row.keys()-set(schema)))


def analyze(root):
    folder = root/"reviews"/ID
    _, design, _, items, prior = prepare(root, folder)
    final = read(folder/"final.json")
    schema = read(SCHEMA)["schema"]
    ensure(final["design"] == filehash(folder/"design.json") and final["final"], "Incomplete review")
    groups = {name:[{}, {}] for name in ARMS}
    missing, errors, counts = Counter(), Counter(), Counter()
    for key, (meta, _) in items.items():
        name, sid = meta["run"], meta["sid"]
        rev = int(meta["repeat"])
        old = final["observations"][name][rev][sid]
        ensure(old["key"] == key and old["flip"] == meta["flip"], "Reading identity")
        parent = root/"reviews"/STUDY/ARMS[name] if key in prior else folder
        record = history(parent/"answers"/key, old["signature"])[-1]
        ensure(record["key"] == key, "Response identity")
        if record["state"]!="received" or record["response"]["meta"]["finish_reason"]!="stop":
            errors["no_stop"] += 1
            continue
        result = verdict(record["response"]["raw"], schema, old["flip"])
        if not result:
            ensure(not old.get("parsed"), "Missing valid original vote")
            errors["no_vote"] += 1
            continue
        if old.get("parsed"):
            ensure(all(old[k] == result[k] for k in ("same","together","gap_g","gap_h","gap_unclear")),
                   "Inconsistent parsed vote")
        else:
            missing[name+" "+" ".join(result["missing"])] += 1
        counts[name+" "+meta["lang"]+" "+("G first" if old["flip"] else "H first")] += 1
        groups[name][rev][sid] = result
    out = dict(code=filehash(Path(__file__)), parent=filehash(folder/"final.json"),
               errors=dict(errors), original_invalid=dict(missing), counts=dict(counts), votes=groups, scopes={})
    print("available", sum(counts.values()), "invalid original", dict(missing), "unresolved", dict(errors))
    for lang in ("all", "ru", "en"):
        ids = sorted(i for i, d in design["assigned"].items() if lang=="all" or d["lang"]==lang)
        compared = contrast(ids, *groups.values(), "vote")
        out["scopes"][lang] = compared
        print(lang, compared["n"])
        for k, s in compared["scores"].items():
            print(k, s["counts"], "bounds", [round(x,4) for x in s["bounds_second_minus_first"]],
                  "p", round(s["votes_first_minus_second"]["p_two_sided"], 5))
    return out


if __name__ == "__main__":
    os.umask(0o077)
    base = Path(sys.argv[1]).resolve(strict=True)
    target = base/"reviews"/"vote-sensitivity-v1"
    with lock(target/".lock"):
        seal(target/"assessment.json", analyze(base))
