"""Finite downstream jobs for the first 11 registered blocks. Never dispatch a writer.

The model-reading stage can start only after all designated writer cohorts
are complete and all logged HTTP activity has ended. Measuring may continue.
No automatic promotion of disputed cases, publication or detector training.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from pipeline.io import filehash, lock, read
from .assessment import ensure
from .final18_build import BLOCKS, PILOT, DESIGN
from .final18_reader import OUT as READ
from .replication import seal

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("R", "."))
HOME = Path(os.environ.get("F", "."))
RUNS = ROOT/"lab/runs"
QUEUE = HOME/"queue-02-11"
WARD = HOME/"final18-follow-v1"
NAMES = BLOCKS[:11]
WIRE = Path(__file__).with_name("final18_wire.py")
EXT = HOME/"final18-external-v1"
LATER = ("mgt1-multi","semeval24-multi","m4","ainl","gpabench2",
         "coat","detectrl-x","raid","coffeebank")


def session_counts(sessions):
    ensure(sessions and sum(d["status"] == "complete" for d in sessions) == 1
           and all(d["status"] in ("failed", "complete") and d["active_requests"] == 0 and
                   d["open_streams"] == 0 and 0 <= d["peak_active_requests"] <= 20 and
                   0 <= d["peak_open_streams"] <= 20 for d in sessions),
           "Unresolved or unsafe transport")
    return sum(d["attempts_started"] for d in sessions)


def child(module, *args):
    print("stage", module, *args, flush=True)
    subprocess.run([sys.executable, "-B", "-u", "-m", "research_protocol.final18_"+module, *args],
                   cwd=HERE, env=dict(os.environ, PYTHONPATH=str(HERE)), check=True)


def wire(name):
    p = RUNS/name/"result"
    metadata = read(ROOT/"checks"/(name+"-code.json"))
    ensure(metadata["panel"] == filehash(p/"input/manifest.json") and
           metadata["policy"] == filehash(HERE/"research_protocol/final18_quality.py"),
           "Changed scientific configuration")
    attempts = session_counts([read(f) for f in (p/"generation/sessions").glob("*.json")])
    folder = ROOT/"code"/name
    subprocess.run([sys.executable, "-B", "-u", str(WIRE), name],
                   cwd=folder, env=dict(os.environ, PYTHONPATH=str(folder)), check=True)
    output = HOME/"final18-wire-v1"/(name+".json")
    note = read(output)
    ensure(note["attempts"] == attempts and note["cohort"] == filehash(p/"cohort.json")
           and note["code"] == filehash(WIRE), "Unattached evidence")
    return filehash(output)


def evidence(name):
    note = read(HOME/"final18-wire-v1"/(name+".json"))
    rows = read(READ/name/"readings.json")["decisions"]
    stable = {k:v for k,v in note["details"].items() if v["g"]}
    ensure(rows.keys() == stable.keys(), "Read and delivered populations differ")
    flags, totals = {}, Counter()
    for sid, v in stable.items():
        outcome = rows[sid]["status"]
        ensure(outcome in ("pass","reject","hold"), "Missing final review")
        lang = v["lang"]
        totals[lang+"/"+outcome] += 1
        why = v["summary"]["flags"]
        for code in why:
            totals[lang+"/"+code+"/"+outcome] += 1
        if why or outcome == "hold":
            flags[sid] = dict(h=v["h"], g=v["g"], status=outcome, flags=why,
                              brief_sha=v["summary"]["sha256"], lang=lang)
    packed = dict(wire=filehash(HOME/"final18-wire-v1"/(name+".json")),
                  reading=filehash(READ/name/"readings.json"), counts=dict(totals), inspect=flags)
    seal(WARD/(name+".json"), packed)
    print("review evidence", name, dict(totals), flush=True)


def precondition():
    ensure(QUEUE.is_dir() and len(NAMES) == 11 and
           set(read(QUEUE/"plan.json")["builds"]) == set(NAMES[1:]), "Unexpected queue")
    record = read(ROOT/"checks"/(DESIGN+".json"))
    for name in NAMES:
        ensure(record["manifests"][name] == filehash(ROOT/"datasets"/name/"manifest.json"),
               "Panel has changed")
    plan = dict(queue=filehash(QUEUE/"plan.json"), script=filehash(Path(__file__)),
                wire=filehash(WIRE), sources=filehash(ROOT/"checks"/(DESIGN+".json")),
                pilot=wire(PILOT), initial=wire(NAMES[0]))
    evidence(NAMES[0])
    seal(WARD/"plan.json", plan)
    return plan


def await_input(paths, limit, stop=None):
    until = time.monotonic()+limit*3600
    while not all(p.is_file() for p in paths):
        if stop and stop.is_file():
            ensure(read(stop)["complete"], "Upstream stopped before completing inputs")
        ensure(time.monotonic() < until, "Upstream incomplete, no unbounded wait")
        time.sleep(45)


def readings():
    plan = read(WARD/"plan.json")
    ensure(plan["script"] == filehash(Path(__file__)) and plan["wire"] == filehash(WIRE)
           and plan["queue"] == filehash(QUEUE/"plan.json"), "Changed workflow")
    # Bind one immutable set of generator receipts before any reader can submit work.
    await_input([RUNS/n/"result/cohort.json" for n in NAMES], 15, QUEUE/"queue-result.json")
    ensure(not (QUEUE/"pause").exists(), "User pause, no reading")
    bound = {NAMES[0]: plan["initial"]}
    for name in NAMES[1:]:
        bound[name] = wire(name)
    seal(WARD/"cohorts.json", bound)
    ensure(not (QUEUE/"pause").exists(), "User pause, no reading")
    child("reader", "--first","2","--last","11","--send")
    for name in NAMES[1:]:
        evidence(name)
    child("delivery", "--first","2","--last","11")
    seal(WARD/"read.json", {n:filehash(READ/n/"readings.json") for n in NAMES})


def coverage():
    until = time.monotonic() + 22*3600
    pending = dict(enumerate(NAMES, 1))
    while pending:
        for i, n in list(pending.items()):
            if (HOME/(n+".verified.json")).is_file():
                child("freeze","audit","--first",str(i),"--last",str(i))
                pending.pop(i)
        if not pending:
            break
        end = QUEUE/"queue-result.json"
        ensure((not end.exists() or read(end)["complete"]) and time.monotonic() < until,
               "Not all archives were verified")
        time.sleep(45)
    await_input([WARD/"read.json"], 6)
    child("freeze","inventory","--last","11")
    seal(WARD/"inventory.json", {n:filehash(HOME/"final18-block-checks-v1"/(n+".json"))
                                for n in NAMES})


def external():
    pending = set(LATER)
    until = time.monotonic()+20*3600
    issues = []
    while pending and time.monotonic() < until:
        for slug in sorted(pending):
            label = EXT/slug/"execution.json"
            if not label.is_file():
                continue
            try:
                child("primary", slug)
                child("length", slug)
            except Exception:
                issues.append(slug)
                traceback.print_exc()
            pending.remove(slug)
        if pending:
            time.sleep(60)
    print("not ready",sorted(pending),"review",issues,flush=True)
    ensure(not pending and not issues, "Some control panels not verified")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("precondition","readings","coverage","external"))
    args = cli.parse_args()
    with lock(WARD/(args.step+".lock")):
        {"precondition":precondition,"readings":readings,
         "coverage":coverage,"external":external}[args.step]()
    print("finished", args.step, flush=True)
