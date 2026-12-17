"""Frozen replay order. One generator per account and one concurrent postprocessing job."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from generation.records import digest
from pipeline.io import filehash, lock, read, save
from . import replay_input
from .replay_build import ROOT, git, prepare
from .replay_catalog import pair_for, series, version
from .replay_context import _NEED

# Anchor the series with V42 and V2. Recover the earlier bilingual comparison
# and include a direct procedure early. The order never depends on measured KL.
ORDER = tuple("""v42 v02 v44 v10 v19 v29 v11 v53 v52 v16 v30 v54 v55 v35b
v39 v01 v40 v03 v41 v04 v43 v05 v45 v06 v46 v07 v47 v08 v37a v09 v12
v13 v15 v17 v20 v24 v25 v26 v31 v32 v57 v58 v59 v56 v49 v50 t70 t115 p85""".split())
DISK_FLOOR = 30 * 1024**3


def registration():
    arms, aliases, combinations = series()
    if len(ORDER) != len(arms) or set(ORDER) != set(arms):
        raise ValueError("Missing or repeated arm")
    return dict(order=ORDER, conditions={k:digest(pair_for(k)) for k in ORDER},
                aliases=aliases, combinations=combinations, input=replay_input.PANEL)


def generation_done(folder):
    # cohort.json is created only after the account guard exits. The driver
    # never resumes an unclassified run from a stale cohort.
    path = folder / "result/cohort.json"
    if not path.exists():
        return False
    rows = read(path)
    if (len(rows) != 80 or len({r["source_id"] for r in rows}) != 80
            or any(r["status"] != "ok" for r in rows)):
        raise ValueError("Incomplete cohort")
    return True


def now():
    return datetime.now(timezone.utc).isoformat()


def state(root, key):
    directory = root / "lab/runs" / version(key)
    sessions = list((directory / "result/generation/sessions").glob("*.json"))
    if not sessions:
        return {}
    s = read(max(sessions, key=lambda p:p.stat().st_mtime_ns))
    if max(s["peak_active_requests"], s["peak_open_streams"]) > 20:
        raise RuntimeError("Quota invariant broken")
    return s


def summary(root, key):
    return root / "assessment" / version(key) / "whole/summary.json"


def record_event(folder, key, event):
    with (folder / "events.tsv").open("a", encoding="utf-8") as f:
        print(now(), key, event, file=f, sep="\t")
    print(now(), key, event, flush=True)


def call(log, cwd, *args):
    with log.open("ab") as output:
        return subprocess.Popen([sys.executable, "-B", "-u", *map(str, args)], cwd=cwd,
                                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)


def check_checkout(root, key):
    name = version(key)
    dst = root / "code" / name
    code = read(root / "checks" / (name + "-code.json"))
    if (code["run_id"] != name or code["git_head"] != git(dst, "rev-parse", "HEAD") or code["arm"] != key
            or code["profile"] != filehash(dst / "profiles/final.json")
            or code["pair"] != filehash(dst / "prompts/pair.json")
            or git(dst, "status", "--porcelain", "--untracked-files=no")
            or {k:v for k,v in read(dst / "prompts/pair.json").items()
                if k != "context_sha256"} != pair_for(key)):
        raise ValueError("Private checkout changed")
    return dst


def run_one(root, key, log, *, resume=False):
    name = version(key)
    if not (root / "code" / name).exists() and not resume:
        prepare(root, key)
    dst = check_checkout(root, key)
    if (root / "lab/runs" / name).exists() != resume:
        raise ValueError("Existing task needs explicit recovery")
    return call(log, dst, "run.py", "start", "--dataset", root / "datasets" / replay_input.PANEL,
                "--workspace", root / "lab", "--run", name, "--config", "profiles/final.json", "--foreground")


def classify_failure(session):
    error = session.get("error") or ""
    if session.get("status") == "failed" and "Replay answer budget exhausted" in error:
        return "incomplete"
    return "stopped"


def launch(root, *, takeover=None, recovery=False, resume_v3=False, drain=False):
    folder = root / "replay16"
    if drain and (not recovery or resume_v3 or takeover is None):
        raise ValueError("A drain requires an existing batch-v3 transfer")
    if resume_v3 and (not recovery or takeover is not None):
        raise ValueError("Use the existing batch-v3 checkpoint only")
    if recovery and takeover is None and not resume_v3:
        raise ValueError("Recovery requires a verified transfer")
    work = folder / ("batch-v3" if recovery else "batch-v1" if takeover is None else "batch-v2")
    work.mkdir(parents=True, exist_ok=True)
    os.environ["SCIDAT_PARENT_WORKSPACE"] = str(root / "lab")
    with lock(folder / "queue.lock"):
        if recovery:
            from .replay_continue import coverage_stage, verify_parent
            if drain:
                from .replay_pause import check_transfer
                check_transfer(root, takeover)
            elif resume_v3:
                from .replay_checkpoint import inspect
                takeover = inspect(root, record=True)
            else:
                verify_parent(root, takeover)
        elif (folder / "batch-v3/plan.json").exists():
            raise RuntimeError("The original queue was recovered")
        if takeover is None and (folder / "batch-v2/handoff.json").is_file():
            raise RuntimeError("The original queue was transferred")
        replay_input.verify(root)
        plan = registration() if takeover is None else takeover.plan
        if not (resume_v3 or drain):
            plan.update(manifest=filehash(root / "datasets" / replay_input.PANEL / "manifest.json"),
                        source=git(ROOT, "rev-parse", "HEAD"))
        frozen = work / "plan.json"
        if frozen.exists():
            if digest(read(frozen)) != digest(plan):
                raise ValueError("Queue registration changed")
        else:
            save(frozen, plan)
        status_path = work / "status.json"
        if takeover is not None and not status_path.exists():
            save(status_path, dict(updated=now(), stages=takeover.stages))
        stages = read(status_path)["stages"] if status_path.exists() else {}
        first = folder / "v42.log"
        if not first.is_file():
            raise ValueError("Expected the separately started anchor")
        stages.setdefault("v42", "anchor")
        jobs = {} if takeover is None else takeover.jobs
        order = ORDER if takeover is None else plan["order"]
        if drain:
            # Keep the entire registered plan on disk. Only inherited entries
            # may reach assessment, audit or a transport retry of the SAME run.
            order = tuple(k for k in order if k in stages)
        index = None
        published = ()
        def mark(k, stage):
            stages[k] = stage
            save(status_path, dict(updated=now(), stages=stages))
            record_event(work, k, stage)
        def verify_pin(k):
            if takeover is not None:
                path = root / "checks" / (version(k) + "-code.json")
                if plan["checkouts"][k] != filehash(path):
                    raise ValueError("Materialized checkout receipt changed")
        while True:
            busy = False
            for key, stage in list(stages.items()):
                name = version(key)
                dst, log = root / "code" / name, work / (key + ".log")
                if stage == "anchor":
                    with first.open("rb") as f:
                        f.seek(max(0, first.stat().st_size - 256))
                        lines = f.read().splitlines()
                    if any(s.startswith(b"exit=") for s in lines):
                        if b"ASSESSED" in lines and summary(root, key).is_file():
                            mark(key, "auditing")
                        else:
                            mark(key, classify_failure(state(root, key)))
                elif stage in ("running", "assessing", "auditing"):
                    if key not in jobs:
                        if stage == "running":
                            if (root / "lab/runs" / name / "receipt.json").exists():
                                mark(key, "assessing")
                            else:
                                raise RuntimeError("Check prior generation process before recovery")
                        else:
                            if stage == "auditing":
                                jobs[key] = call(log, dst, ROOT / "research_protocol/replay_audit.py", root, name)
                            else:
                                jobs[key] = call(log, dst, "-m", "research_protocol.assessment",
                                                 root, name, "--whole-only")
                    elif jobs[key].poll() is not None:
                        p = jobs.pop(key)
                        if p.returncode:
                            failure = classify_failure(state(root, key)) if stage == "running" else "stopped"
                            if takeover is not None and stage == "running" and failure == "stopped":
                                from .replay_recovery import can_resume
                                if can_resume(root, key):
                                    verify_pin(key)
                                    record_event(work, key, "one_transport_resume")
                                    jobs[key] = run_one(root, key, log, resume=True)
                                    busy = True
                                    continue
                            mark(key, failure)
                        else:
                            next_stage = {"running":"assessing", "assessing":"auditing",
                                          "auditing":"complete"}[stage]
                            if recovery and stage == "auditing":
                                next_stage = coverage_stage(root, key)
                            mark(key, next_stage)
                if stages[key] in ("anchor", "running"):
                    busy |= not generation_done(root / "lab/runs" / name)
            if index is not None and index.poll() is not None:
                if index.returncode:
                    raise RuntimeError("Reconciliation failed. Inspect analysis.log")
                index = None
            if "stopped" in stages.values():
                raise RuntimeError("Technical stop. Inspect job logs before further launches")
            active = sum(s in ("anchor","running","assessing","auditing") for s in stages.values())
            pending = [k for k in order if k not in stages]
            done = tuple(version(k) for k in order if stages.get(k) == "complete")
            if index is None and done and done != published:
                index = call(work / "analysis.log", ROOT, "-m", "research_protocol.replay_analysis", root, *done)
                published = done
            if not pending and not active and index is None:
                if drain:
                    from .replay_pause import seal_pause
                    seal_pause(root, stages, done)
                record_event(work, "queue", "paused" if drain else "finished")
                return
            if drain and pending:
                raise RuntimeError("Cannot schedule a new version while draining")
            if pending and not busy and active < 2:
                key = pending[0]
                needs = set(_NEED.get(key, ()))
                if needs - set(done):
                    if any(version(k) in needs and stages.get(k) in
                           ("incomplete", "partial_coverage", "missing_parent") for k in stages):
                        mark(key, "missing_parent")
                        continue
                else:
                    if shutil.disk_usage(root).free < DISK_FLOOR:
                        raise RuntimeError("Reserve 30 GiB before starting another arm")
                    verify_pin(key)
                    mark(key, "preparing")
                    jobs[key] = run_one(root, key, work / (key + ".log"))
                    mark(key, "running")
            if "preparing" in stages.values():
                raise RuntimeError("Prior checkout build interrupted")
            time.sleep(5)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    os.umask(0o077)
    launch(cli.parse_args().root.resolve(strict=True))
