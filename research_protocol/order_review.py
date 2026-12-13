"""Complete the reversed reading of every existing pair, with no re-generation of documents."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import os
import threading

from generation.protocol import settings
from generation.records import digest, utc
from generation.runner import Counters
from generation.transport import Redup
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import production_lock
from .independence import delta
from .purpose_reader import PARALLEL, SCHEMA, STUDY, request, review
from .purpose_outcomes import decision, overview, compare, CHECKS, SCORES
from .replication import CONTROL, FRESH, seal, ensure

ID = "purpose-order-260-v1"


def prepare(root, target):
    original = root / "reviews" / STUDY / "replication"
    plan = read(original / "plan.json")
    results = read(original / "provisional.json")
    cfg = settings({})
    ensure(results["plan"] == filehash(original / "plan.json") and plan["template"] == filehash(SCHEMA)
           and plan["provider_profile"] == digest(cfg) and plan["concurrency"] == PARALLEL == 20
           and plan["runs"] == [CONTROL, FRESH] and plan["deadline"] == 7200, "Original study changed")
    template = read(SCHEMA)
    inputs, items, prior = {}, {}, {}
    for run in plan["runs"]:
        path = root / "lab/runs" / run / "result"
        ensure(all(filehash(path / k) == v for k,v in plan["hashes"][run].items()), "Run drift")
        candidates = [m for m in read(path / "cohort.json") if m["status"] == "ok"]
        for row in candidates:
            sid = row["source_id"]
            pair = tuple(path.joinpath(*safe_parts(row[k+"_path"])).read_bytes().decode()
                         for k in ("source", "article"))
            key = digest([STUDY, "replication", run, sid, False])
            meta = plan["records"][key]
            ensure((meta["run"], meta["sid"], meta["repeat"], meta["lang"]) == (run, sid, False, row["lang"])
                   and [hexdigest(s.encode()) for s in pair] == [meta["h"], meta["g"]], "Reader pairing")
            first = pair[::-1] if meta["flip"] else pair
            second = first[::-1]
            score = decision(original/"answers"/key, key, meta, plan["reader"], template, first)
            ensure(score == results["arms"][run]["main"][sid], "Initial review changed")
            reverse = dict(meta, flip=not meta["flip"], repeat=True)
            again = digest([STUDY, "replication", run, sid, True])
            if again in plan["records"]:
                ensure(reverse == plan["records"][again], "Unexpected repeat")
                prior[again] = decision(original/"answers"/again, again, reverse, plan["reader"], template, second)
                ensure(prior[again] == results["arms"][run]["reverse"][sid], "Prior comparison changed")
            else:
                again = digest([ID, key, "opposite"])
                inputs[again] = request(plan["reader"], template, meta["lang"], second)
            ensure(again not in items, "Duplicate reversed review")
            items[again] = (reverse, second)
    ensure(len(inputs) == 459 and len(prior) == 60 and len(items) == 519, "Missing or selected comparisons")
    seal(target/"design.json", dict(study=ID, source=results["plan"], original=filehash(original/"provisional.json"),
         reader=plan["reader"], template=plan["template"], items={k: v[0] for k,v in items.items()},
         requests={k:digest(x) for k,x in inputs.items()}, prior=sorted(prior), code=filehash(Path(__file__))))
    print("verified eligible", len(items), "existing reverse", len(prior), "additional", len(inputs), flush=True)
    return cfg, plan, results, items, inputs, prior, original


def collect(root, target, cfg, inputs):
    import run
    run.ROOT = root / "release-validation"
    run.runtime_environment(True)
    api = Redup(cfg, os.environ.get("LLM_API_KEY"))
    counters, stop = Counters(), threading.Event()
    status = Counter()
    with production_lock(), ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        tasks = [pool.submit(review, k, inputs[k], target/"answers"/k, api, cfg, counters, stop)
                 for k in sorted(inputs)]
        try:
            for n, f in enumerate(as_completed(tasks), 1):
                status[f.result()] += 1
                if n % 25 == 0 or n == len(tasks):
                    print(utc(), n, len(tasks), dict(status), counters.view(), flush=True)
        except BaseException:
            stop.set()
            raise
    ensure(counters.view()["peak_active_requests"] <= PARALLEL and not counters.view()["active_requests"],
           "Concurrent request ceiling")


def analyze(target, plan, results, items, prior, original, final):
    template = read(SCHEMA)
    arms = results["arms"]
    rev = {run:{} for run in arms}
    for key, (meta, pair) in items.items():
        obs = prior[key] if key in prior else decision(target/"answers"/key, key, meta, plan["reader"], template, pair)
        name, sid = meta["run"], meta["sid"]
        ensure(arms[name]["main"][sid]["flip"] != obs["flip"], "Same order")
        rev[name][sid] = obs
    receipt = dict(design=filehash(target/"design.json"), reverse=rev, summary={})
    if final:
        delivered = read(original/"final.json")
        ensure(delivered["final"] and delivered["arms"] == arms and delivered["plan"] == results["plan"]
               and delivered["archives"] == filehash(original/"archives.json"), "Parent audits disagree")
        receipt["parents"] = filehash(original/"archives.json")
    for lang in ("all", "ru", "en"):
        ids = sorted(i for i, d in plan["assigned"].items() if lang=="all" or d["lang"]==lang)
        summary = {k:overview(ids, arms[k]["main"], rev[k]) for k in arms}
        aligned = {}
        for check in CHECKS:
            joint = [i for i in ids if all(seq.get(i, {}).get(check, False)
                     for run in arms for seq in (arms[run]["main"], rev[run]))]
            scores = {}
            for metric in (*SCORES, "gap_h"):
                votes = {}
                for run in arms:
                    votes[run] = [int(arms[run]["main"][i][metric])+int(rev[run][i][metric]) for i in joint]
                scores[metric] = dict(counts={k:[a.count(0),a.count(1),a.count(2)] for k,a in votes.items()},
                                      paired_order_support=delta(votes[CONTROL], votes[FRESH]) if joint else None)
            aligned[check] = dict(n=len(joint), scores=scores)
        changes = compare(ids, rev[CONTROL], rev[FRESH])
        by_position = {}
        for flip in (False, True):
            oriented = {name:{k: (v if v["flip"] == flip else rev[name][k])
                              for k,v in arms[name]["main"].items()} for name in arms}
            by_position["human_second" if flip else "human_first"] = compare(ids, oriented[CONTROL], oriented[FRESH])
        receipt["summary"][lang] = dict(by_arm=summary, reverse=changes, aligned=aligned,
                                       by_position=by_position)
        for k in arms:
            s = summary[k]["strict"]
            print(lang, k, "with two verified readings", s["reversed"], s["differences"], flush=True)
        print(lang, "common with four readings", aligned["strict"]["n"],
              {k:aligned["strict"]["scores"][k]["counts"] for k in ("together","gap_g")}, flush=True)
    seal(target/("final.json" if final else "provisional.json"), receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("verify", "read", "report", "final"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    target = root / "reviews" / ID
    with lock(target/".lock"):
        cfg, plan, source, items, inputs, previous, base = prepare(root, target)
        if args.phase == "read":
            collect(root, target, cfg, inputs)
        if args.phase != "verify":
            analyze(target, plan, source, items, previous, base, args.phase=="final")


if __name__ == "__main__":
    main()
