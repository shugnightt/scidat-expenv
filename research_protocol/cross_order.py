"""Paired, order-complete review of a frozen development contrast.

Reuse every prior response, irrespective of its decision or validity. Only the
orders that were never assigned can generate additional requests.
"""
import argparse
import os
from pathlib import Path

from generation.protocol import settings
from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.segment_source import open_parent
from .brief_contrast import EVIDENCE
from .independence import delta
from .order_review import collect
from .purpose_outcomes import decision, overview, compare, CHECKS, SCORES
from .purpose_reader import PARALLEL, SCHEMA, STUDY, request, plan_order
from .replication import PILOT, ensure, seal

ID = "cross-order-37b-39-v1"
ARMS = {PILOT: "development", EVIDENCE: "evidence"}


def prepare(root, target):
    cfg = settings({})
    template = read(SCHEMA)
    inputs, items, prior, origins = {}, {}, {}, {}
    shared = None
    for run, panel in ARMS.items():
        folder = root / "reviews" / STUDY / panel
        plan = read(folder / "plan.json")
        source = read(folder / "provisional.json")
        base = root / "lab/runs" / run / "result"
        ensure(plan["panel"] == panel == source["panel"] and plan["id"] == STUDY
               and plan["template"] == filehash(SCHEMA) and plan["provider_profile"] == digest(cfg)
               and plan["concurrency"] == PARALLEL == 20 and plan["deadline"] == 7200
               and source["plan"] == filehash(folder/"plan.json") and not source["final"],
               "Unknown reader or parent")
        ensure(all(filehash(base/p) == v for p, v in plan["hashes"][run].items()), "Parent changed")
        match = {k: plan[k] for k in ("assigned", "reader", "template", "deadline")}
        if shared is None:
            shared = match
        ensure(shared == match, "Different subjects or reader")
        origins[run] = dict(plan=source["plan"], report=filehash(folder/"provisional.json"))
        docs = read(base/"input/manifest.json")["documents"]
        flips, repeats = plan_order(docs, panel)
        ensure({d["source_id"]: {k:d[k] for k in ("lang", "quintile", "sha256")} for d in docs}
               == shared["assigned"], "Roster drift")
        cohort = read(base/"cohort.json")
        ensure(len(cohort) == len(shared["assigned"]) == 60 and
               {r["source_id"] for r in cohort} == set(shared["assigned"]), "Incomplete cohort")
        found = set()
        for row in cohort:
            if row["status"] != "ok":
                ensure(row["status"] == "excluded" and row["reason"], "Unknown exclusion")
                continue
            sid = row["source_id"]
            pair = tuple(base.joinpath(*safe_parts(row[k+"_path"])).read_bytes().decode()
                         for k in ("source", "article"))
            ensure([hexdigest(s.encode()) for s in pair] ==
                   [shared["assigned"][sid]["sha256"], row["article_sha256"]], "Text changed")
            main = plan["records"][digest([STUDY, panel, run, sid, False])]
            ensure(main["h"] == row["source_sha256"] and main["g"] == row["article_sha256"]
                   and main["lang"] == row["lang"] and main["run"] == run and main["sid"] == sid
                   and row["article_meta"]["finish_reason"] == "stop", "Pair changed")
            for reverse in (False, True):
                old = digest([STUDY, panel, run, sid, reverse])
                meta = dict(main, flip=(sid in flips) != reverse, repeat=reverse)
                ordered = pair[::-1] if meta["flip"] else pair
                if not reverse or sid in repeats:
                    ensure(plan["records"][old] == meta, "Wrong prior order")
                    found.add(old)
                    obs = decision(folder/"answers"/old, old, meta, plan["reader"], template, ordered)
                    arm = source["arms"][run]
                    ensure(obs == arm["reverse" if reverse else "main"][sid], "Review drift")
                    prior[old] = obs
                    key = old
                else:
                    ensure(old not in plan["records"], "Repeated review")
                    key = digest([ID, old])
                    inputs[key] = request(plan["reader"], template, meta["lang"], ordered)
                ensure(key not in items, "Duplicate assessment")
                items[key] = (meta, ordered)
        ensure(found == {k for k, v in plan["records"].items() if v["run"] == run}, "Unused prior")
    ensure(len(items) == 238 and len(prior) == 139 and len(inputs) == 99, "Incorrect design")
    design = dict(study=ID, origins=origins, **shared, items={k: v[0] for k, v in items.items()},
                  prior=sorted(prior), requests={k:digest(x) for k,x in inputs.items()},
                  code=filehash(Path(__file__)))
    seal(target/"design.json", design)
    print("verified orders", len(items), "reused", len(prior), "additional", len(inputs), flush=True)
    return cfg, design, inputs, items, prior


def contrast(ids, left, right, check):
    """Four decisions per parent. Missing readings leave [0,1] per binary verdict."""
    joint = [i for i in ids if all(seq.get(i, {}).get(check, False) for seq in (*left, *right))]
    result = dict(assigned=len(ids), n=len(joint), scores={})
    for metric in (*SCORES, "gap_h", "gap_unclear"):
        counts, votes, intervals = [], [], []
        for arm in (left, right):
            v = [sum(seq[i][metric] for seq in arm) for i in joint]
            counts.append([v.count(j) for j in (0, 1, 2)])
            votes.append(v)
            available = [seq[i][metric] for i in ids for seq in arm if seq.get(i, {}).get(check)]
            intervals.append((sum(available), sum(available) + 2*len(ids) - len(available)))
        a, b = intervals
        bounds = [(b[0]-a[1])/(2*len(ids)), (b[1]-a[0])/(2*len(ids))]
        effect = delta(*votes) if joint else None
        result["scores"][metric] = dict(counts=counts, votes_first_minus_second=effect,
                                         bounds_second_minus_first=bounds)
    return result


def report(root, target, design, items, prior, final):
    by_run = {run: [{}, {}] for run in ARMS}
    template = read(SCHEMA)
    for key, (meta, pair) in items.items():
        row = prior.get(key) or decision(target/"answers"/key, key, meta, design["reader"], template, pair)
        ensure(meta["flip"] == row["flip"] and row["key"] == key, "Orientation mismatch")
        by_run[meta["run"]][int(meta["repeat"])][meta["sid"]] = row
    receipt = dict(design=filehash(target/"design.json"), observations=by_run,
                   parents={}, scopes={}, final=final)
    if final:
        for run, panel in ARMS.items():
            folder = root/"reviews"/STUDY/panel
            parent = read(folder/"final.json")
            ensure(parent["final"] and parent["plan"] == design["origins"][run]["plan"] and
                   parent["arms"] == read(folder/"provisional.json")["arms"] and
                   parent["archives"] == filehash(folder/"archives.json"), "Parent receipt drift")
            with open_parent(root/"lab/exports"/(run+".zip")) as archive:
                ensure(archive.run_id == run and archive.lineage == read(folder/"archives.json")["lineage"][run],
                       "Parent archive changed")
            receipt["parents"][run] = filehash(folder/"final.json")
    for lang in ("all", "ru", "en"):
        ids = sorted(i for i, d in design["assigned"].items() if lang=="all" or d["lang"]==lang)
        arms = {run:overview(ids, *group) for run,group in by_run.items()}
        aligned = {check:contrast(ids, *by_run.values(), check) for check in CHECKS}
        oriented = {}
        for flip in (False, True):
            rows = [{i:(v if v["flip"] == flip else other[i]) for i,v in main.items()}
                    for main, other in by_run.values()]
            oriented["human_second" if flip else "human_first"] = compare(ids, *rows)
        receipt["scopes"][lang] = dict(arms=arms, aligned=aligned, position=oriented)
        strict = aligned["strict"]
        print(lang, "common", strict["n"], {k:v["counts"] for k,v in strict["scores"].items()}, flush=True)
    seal(target/("final.json" if final else "provisional.json"), receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("verify", "read", "report", "final"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    target = root/"reviews"/ID
    with lock(target/".lock"):
        cfg, design, inputs, items, prior = prepare(root, target)
        if args.phase == "read":
            collect(root, target, cfg, inputs)
        if args.phase != "verify":
            report(root, target, design, items, prior, args.phase=="final")


if __name__ == "__main__":
    main()
