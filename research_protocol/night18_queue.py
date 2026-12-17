"""Autonomous server queue for the fixed 30 panels. No network client in this process."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback

from generation.records import read_record
from pipeline.io import filehash, lock, read, save
from research_protocol.night18_panels import BLOCKS, PANEL, PILOT, SHA256
from research_protocol.night18_score import score
from research_protocol.replay_recovery import _transient

BASE = Path(__file__).resolve().parents[1]
PROGRAM = Path(sys.executable)
ROOT = Path(os.environ.get("R", Path.home() / "scidat-recovery-20261213")).resolve()
LAB = ROOT / "lab"
QUEUE = ROOT / "assessment" / "overnight18-v1"
LOG = QUEUE / "events.jsonl"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def event(kind, **fields):
    import json
    line = json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), kind=kind, **fields),
                      ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def git(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, text=True).strip()


def check_build(name):
    c = ROOT / "code" / name
    data = ROOT / "datasets" / name / "manifest.json"
    rec = read(ROOT / "checks" / (name + "-code.json"))
    require(rec["run_id"] == name and filehash(data) == rec["panel"]
            and rec["git_head"] == git(c, "rev-parse", "HEAD")
            and not git(c, "status", "--porcelain", "--untracked-files=no")
            and rec["profile"] == filehash(c / "profiles/final.json")
            and rec["pair"] == filehash(c / "prompts/pair.json")
            and rec["policy"] == filehash(c / "generation/night18_quality.py")
            == filehash(BASE / "research_protocol/night18_quality.py")
            and rec["builder"] == filehash(BASE / "research_protocol/night18_build.py"),
            "Build drift " + name)
    return rec


def plan():
    sector = read(ROOT / "checks" / (PANEL + "-blocks.json"))
    require(sector["package_sha256"] == SHA256 and sector["groups"] == [list(BLOCKS[:15]), list(BLOCKS[15:])],
            "Partition mismatch")
    builds = {name: check_build(name) for name in BLOCKS}
    require({k: r["panel"] for k, r in builds.items()} == sector["manifests"], "Wrong block input")
    require(len({x["source"] for x in builds.values()}) == 1, "Several source commits")
    require(read(QUEUE / "pilot.json")["n_per_language"] == 2, "Pilot incomplete")
    check_build(PILOT)
    require((ROOT / "assessment" / PILOT / "whole" / "summary.json").is_file(), "Pilot assessment")
    p = QUEUE / "plan.json"
    entry = dict(queue=filehash(Path(__file__)), git=git(BASE, "rev-parse", "HEAD"),
                 block1=BLOCKS[:15], block2=BLOCKS[15:], runs=builds, package=SHA256,
                 scoring=filehash(BASE / "research_protocol/night18_score.py"))
    if not p.exists():
        save(p, entry)
    import json
    require(read(p) == json.loads(json.dumps(entry)), "Plan differs")
    event("plan", blocks=len(builds), manifest=filehash(p))


def launch(name):
    check_build(name)
    c = ROOT / "code" / name
    output = QUEUE / (name + ".log")
    cmd = [str(PROGRAM), "-B", "-u", "run.py", "start", "--dataset", str(ROOT / "datasets" / name),
           "--run", name, "--workspace", str(LAB), "--config", "profiles/final.json", "--foreground"]
    with output.open("ab") as log:
        proc = subprocess.Popen(cmd, cwd=c, env=dict(os.environ, PYTHONPATH=str(c)),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    event("started", run=name, pid=proc.pid)
    return proc


def safe_retry(run):
    """Retry a transient transport failure once. Never re-send an unresolved journal."""
    folder = run / "result/generation"
    state = read(run / "status.json")
    sessions = list((folder / "sessions").glob("*.json"))
    if len(sessions) != 1 or state["session"] != 1 or state["status"] != "failed":
        return False
    r = read(sessions[0])
    if r["active_requests"] or r["open_streams"] or r["peak_active_requests"] > 20:
        return False
    if state["stage"] != "generation" or r["status"] != "failed" or r["peak_open_streams"] > 20:
        return False
    if not state["reason"].startswith(("Generation failed for ", "Replay session attempt budget exhausted")):
        return False
    # In-flight threads have exited. Respect any supported provider delay.
    files = sorted((folder / "documents").glob("*/*/attempt-*.json"))
    retry = False
    if not files or len(files) != r["attempts_started"]:
        return False
    for f in files:
        a = read_record(f)
        if a["session_id"] != r["session_id"]:
            return False
        if a["state"] == "failed":
            if not _transient(a):
                return False
            retry |= a["error"]["kind"] != "session_interrupted"
        elif a["state"] not in ("succeeded", "rejected"):
            return False
    return retry


def evaluate(name, done):
    try:
        # Keep each verified block, both complete scientific groups and the running union.
        groups = [([name], name), (done, "combined-" + str(len(done)).zfill(2))]
        for i in [0, 15]:
            group = list(BLOCKS[i:i+15])
            if name in group and set(group).issubset(done):
                groups.append((group, "group-" + str(1 + i // 15)))
        for members, label in groups:
            path = QUEUE / "scores" / (label + ".json")
            z = score(ROOT, members, path)
            event("scores", label=label, n=z["n_per_language"], assigned=z["assigned"],
                  all=z["all"], wins=z["wins"], missing=[x for x in BLOCKS[:BLOCKS.index(name)+1] if x not in done])
        return True
    except Exception:
        event("score_error", run=name)
        traceback.print_exc()
        return False


def capacity():
    """Reserve room for measurement. Only a single HTTP pool and one GPU user."""
    try:
        cg = Path("/sys/fs/cgroup")
        stat = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
        room = int((cg / "memory.max").read_text()) - int(stat["anon"]) - int(stat["kernel"])
        if room < 10 * 1024**3:
            return 1
        if room > 16 * 1024**3 and shutil.disk_usage(ROOT).free > 26 * 1024**3:
            return 10
    except (ValueError, KeyError, OSError):
        pass
    return 2


def supervise():
    running, pending, done, failed = {}, list(BLOCKS), [], []
    checks = []
    stopping = False
    retries = set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        while running or (pending and not stopping):
            free = shutil.disk_usage(ROOT).free // (1024 ** 3)
            if (QUEUE / "pause").exists() or free < 14:
                if not stopping:
                    event("drain", free_gib=free)
                stopping = True
            for name, proc in list(running.items()):
                if proc.poll() is None:
                    continue
                del running[name]
                run = LAB / "runs" / name
                if (run / "receipt.json").is_file():
                    done.append(name)
                    done.sort()
                    event("archived", run=name, rc=proc.returncode)
                    checks.append(pool.submit(evaluate, name, done.copy()))
                    continue
                status = read(run / "status.json") if (run / "status.json").exists() else {}
                failure = status.get("reason") or ""
                post = (run / "result/cohort.json").is_file()
                # Uncertain or permanent failures never result in blind transport retries.
                if (name not in retries and not stopping and not post
                        and status.get("stage") == "generation"
                        and failure.startswith(("Generation failed for ", "Replay session attempt budget exhausted"))):
                    time.sleep(20)
                    if safe_retry(run):
                        retries.add(name)
                        event("retry_transport", run=name)
                        running[name] = launch(name)
                        continue
                if (post and name not in retries and not stopping and
                        status.get("status") == "failed" and
                        any(x in failure for x in ("Stale file handle", "Resource temporarily unavailable",
                                                    "Temporary failure in name resolution", "Interrupted system call"))):
                    # Session.run restores the already successful stage journals.
                    retries.add(name)
                    event("retry_local_io", run=name)
                    running[name] = launch(name)
                    continue
                failed.append(name)
                event("incomplete", run=name, rc=proc.returncode, stage=status.get("stage"))
                # Isolate a document delivery failure. Credentials, provider throttling
                # or repeated infrastructure failures must not trigger a retry storm.
                isolated = failure.startswith("Replay answer budget exhausted") or post
                if not isolated or len(failed) >= 3:
                    stopping = True
                    event("drain_failure", run=name)
            # Generation and GPU have separate account-wide locks in every checkout.
            # The corpus file is written only after all HTTP workers have exited.
            limit = capacity()
            if pending and not stopping and len(running) < limit and all(
                    (LAB / "runs" / n / "result/cohort.json").is_file() for n in running):
                name = pending.pop(0)
                run = LAB / "runs" / name
                if (run / "receipt.json").is_file():
                    done.append(name)
                    checks.append(pool.submit(evaluate, name, done.copy()))
                    continue
                if run.exists():
                    event("existing_unresolved", run=name)
                    pending.insert(0, name)
                    stopping = True
                else:
                    running[name] = launch(name)
            save(QUEUE / "live.json", dict(pid=os.getpid(), archived=done, waiting=pending, failed=failed,
                 running={n: p.pid for n, p in running.items()}, free_gib=free, draining=stopping,
                 capacity=limit, score_checks=sum(f.done() for f in checks),
                 updated_utc=datetime.now(timezone.utc).isoformat()))
            if running:
                time.sleep(6)
    verified = sum(f.result() for f in checks)
    summary = dict(archived=done, waiting=pending, failed=failed, verified=verified,
                   complete=len(done) == verified == len(BLOCKS))
    save(QUEUE / "queue-result.json", summary)
    event("finished", **summary)
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Otherwise check only")
    args = parser.parse_args()
    require(os.environ.get("SCIDAT_PARENT_WORKSPACE") == str(LAB), "Workspace mismatch")
    with lock(QUEUE / "driver.lock"):
        plan()
        if args.run:
            (QUEUE / "scores").mkdir(exist_ok=True)
            sys.exit(supervise())
