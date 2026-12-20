"""Deterministic bilingual series with overlapping generation and measurement.

The controller owns membership. Workers never select articles by scores. The
child run.py process owns the global generator lock and the measurement lock.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from pipeline.status import utc
from . import catalog
from .verify import preflight, verify_generation

ROOT = Path(__file__).resolve().parents[1]
LANGS = ("ru", "en")
PROTOCOL = "source30-r10-v1"
PROFILE = ROOT / "profiles/final.json"
DEFAULT_CATALOG = ROOT / "private/catalog"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hexdigest(canonical(value))


def seal(path, obj):
    if path.exists():
        require(digest(read(path)) == digest(obj), f"Changed frozen data at {path.name}")
    else:
        save(path, obj)


def environment():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", SCIDAT_PROFILE="1", PYTHONDONTWRITEBYTECODE="1")
    from run import runtime_environment
    runtime_environment(False)


def current_code(synthetic):
    from pipeline.iteration import implementation
    if not synthetic:
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
        require(not dirty, "Uncommitted files in live checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return dict(commit=commit, source=digest(implementation()), profile=filehash(PROFILE))


def plan_for(root, args, folder):
    name = folder.name
    require(0 < args.target <= 100000 and len(name) < 90, "Invalid target or name")
    order = catalog.ordered(args.catalog, args.seed)
    previous = sorted(set(args.exclude or []))
    used = set()
    ancestry = {}
    for parent in previous:
        other = root / "studies" / identifier(parent)
        manifest = read(other / "finished.json")
        selected = read(other / "selected.json")
        require(manifest["selected"] == digest(selected) and manifest["synthetic"] == args.synthetic,
                "Invalid previous selection")
        ancestry[parent] = manifest["selected"]
        used.update(selected["used"])
    for lang in LANGS:
        order[lang] = [sid for sid in order[lang] if sid not in used]
        require(len(order[lang]) >= args.target, "Insufficient unique articles")
    require(len(set(order["ru"] + order["en"])) == sum(map(len, order.values())), "Duplicate keys")
    return dict(protocol=PROTOCOL, name=name, target=args.target, synthetic=args.synthetic,
                seed=args.seed, order=order, excluded_by=ancestry, prior_accepted=sorted(used),
                overlap_tail=args.overlap_tail, tail_threshold=5 if args.overlap_tail else 0,
                catalog_receipt=filehash(args.catalog / "receipt.json"), code=current_code(args.synthetic),
                batch_per_language=10, source_match_words=30, internal_repeat_words=50,
                max_completed_answers_per_stage=11, max_simultaneous_requests=20)


def next_batch(plan, batches):
    """No overbooking. In-flight inputs occupy a quota until their outcome is known."""
    target = plan["target"]
    take = []
    for lang in LANGS:
        prior = [sid for b in batches for sid in b["ids"][lang]]
        require(prior == plan["order"][lang][:len(prior)], "Order drift")
        reserved = sum(len(b["accepted"][lang] if "accepted" in b else b["ids"][lang]) for b in batches)
        require(reserved <= target, "Quota exceeded")
        need = min(plan["batch_per_language"], target - reserved)
        take.append(plan["order"][lang][len(prior):len(prior)+need])
    if not any(take):
        return None
    return dict(id=identifier(f"{plan['name']}-b{len(batches)+1:04d}"), ids=dict(zip(LANGS, take)),
                status="planned", assigned=utc())


def batch_inputs(root, batch, corpus):
    from pipeline.iteration import sources_from
    ids = batch["ids"]["ru"] + batch["ids"]["en"]
    path = root / "datasets" / batch["id"]
    catalog.build(corpus, ids, path)
    _, sources = sources_from(path)
    require([s["source_id"] for s in sources] == ids and all(
        s["source_id"] in batch["ids"][s["lang"]] for s in sources), "Input membership")
    require(preflight(sources) == 2*len(ids), "Missing prompt checks")
    return path


def proof(root, batch, synthetic):
    """Check receipt, full ZIP, request semantics, filters and both measurement sides."""
    from pipeline.archive import verify
    from pipeline.analysis import load_observations
    from pipeline.segment_source import check_receipt
    run = batch["id"]
    result = root / "runs" / run / "result"
    receipt = read(root / "exports" / (run + ".receipt.json"))
    check_receipt(receipt, run)
    archive = root / "exports" / (run + ".zip")
    require(filehash(archive) == receipt["sha256"] and archive.stat().st_size == receipt["size"]
            and read(result.parent / "receipt.json") == receipt, "Archive receipt")
    with zipfile.ZipFile(archive) as z:
        verify(z)
    audit = verify_generation(result)
    require(audit["synthetic"] is synthetic, "Generation mode changed")
    roster, readings = load_observations(result)
    members = {r["source_id"]:r for r in roster}
    require(set(members) == set(batch["ids"]["ru"]+batch["ids"]["en"]), "Wrong batch")
    accepted, problems, hashes = {}, [], {}
    for lang in LANGS:
        accepted[lang] = []
        for sid in batch["ids"][lang]:
            row = members[sid]
            require(row["lang"] == lang, "Wrong parent language")
            if row["generated_status"] == row["human_status"] == "ok":
                accepted[lang].append(sid)
                hashes[sid] = row["article_sha256"]
            else:
                problems.append(dict(id=sid, lang=lang, reason=row["reason"]))
    return dict(accepted=accepted, problems=problems, hashes=hashes, zip_sha256=receipt["sha256"],
                signatures=sorted({r["measurement_signature"] for r in readings.values()}),
                audit=audit)


def compact(row):
    fields = ("source_id","segment_id","parent_id","ordinal","lang","origin","status","reason",
              "text_sha256","chars","words","tts","phd","perturbation","shuffle","measurement_signature",
              "N","A","k","sentences","moved")
    return {**{k: row[k] for k in fields if k in row}, "tokens":row["window_coverage"]["n_tokens"]}


def finish_batch(root, folder, batch, synthetic):
    """Worker with no network. Re-open sealed articles and create derivative segments."""
    from . import quality, segment
    run = batch["id"]
    result = root / "runs" / run / "result"
    valid = read(folder / "verified" / (run + ".json"))
    rows = quality.audit(result)
    seal(folder / "quality" / (run + ".json"), rows)
    accepted = {sid for items in valid["accepted"].values() for sid in items}
    cohort = {d["source_id"]:d for d in read(result / "cohort.json")}
    obs = []
    config = read(result / "conditions.json")["settings"]["transforms"]
    for row in read(result / "measurements.json"):
        sid = row["source_id"]
        if sid not in accepted:
            continue
        key = "source" if row["origin"] == "human" else "article"
        body = (result / cohort[sid][key+"_path"]).read_bytes().decode()
        require(hexdigest(body.encode()) == row["text_sha256"], "Text drift")
        sample = dict(source_id=sid, origin=row["origin"], lang=row["lang"], text=body)
        changes = segment._changes(result, sample, row, config)
        obs.append(compact(dict(row, **changes, chars=len(body), words=len(re.findall(r"[^\W_]+",body)))))
    require(len(obs) == 2*len(accepted), "Unpaired article")
    parts = segment.process(result, folder / "segments" / run, synthetic, include_invalid=True)
    require(all(p["parent_id"] in accepted for p in parts), "Wrong segment cohort")
    seal(folder / "observations" / (run + ".json"),
         dict(articles=obs, segments=list(map(compact, parts)), quality=digest(rows)))


def publish(folder, plan, batches, final):
    from .report import publish as render
    whole, segments, checks, used, failed = [], [], [], [], []
    signatures, generated = set(), set()
    for b in batches:
        run = b["id"]
        proof_data = read(folder / "verified" / (run + ".json"))
        obs = read(folder / "observations" / (run + ".json"))
        quality = read(folder / "quality" / (run + ".json"))
        require(proof_data["accepted"] == b["accepted"] and obs["quality"] == digest(quality)
                and digest(obs) == b["digest"], "Changed observations")
        signatures.update(proof_data["signatures"])
        for sid, value in proof_data["hashes"].items():
            require(value not in generated and sid not in used, "Duplicate generated article or source")
            used.append(sid)
            generated.add(value)
        failed.extend(proof_data["audit"]["losses"])
        whole.extend(obs["articles"])
        segments.extend(obs["segments"])
        checks.extend(quality)
    require(len(signatures) <= 1, "Incompatible methods across batches")
    counts = Counter(r["lang"] for r in whole if r["origin"]=="human")
    if final:
        require(all(counts[l] == plan["target"] for l in LANGS), "Final quota mismatch")
    render(folder / "reports", whole, segments, checks)
    for name in ("articles","segments"):
        info = read(folder / "reports" / (name+".json"))
        if name == "articles":
            require(info["stats"]["all"]["n"] == len(used), "Report lost pairs")
    if final:
        selected = dict(accepted=used, used=sorted(set(plan["prior_accepted"]) | set(used)),
                        generation_failures=failed, counts=dict(counts), plan=digest(plan))
        seal(folder / "selected.json", selected)
        seal(folder / "finished.json", dict(selected=digest(selected), synthetic=plan["synthetic"],
             report_hashes={p.name:filehash(p) for p in sorted((folder/"reports").glob("*.json"))},
             batches=len(batches), counts=dict(counts), protocol=PROTOCOL))
    return counts


def _spawn(argv, log, owner=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    options = {}
    if owner is not None:
        fd = owner.fileno()
        options = dict(pass_fds=(fd,), env=dict(os.environ, SCIDAT_OWNER_FD=str(fd)))
    with log.open("ab") as out:
        return subprocess.Popen([sys.executable, "-uB", *map(str, argv)], cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT, **options)


def ready_for_next(root, live, threshold):
    """At most two concurrent generation batches and one extra article worker."""
    if len(live) >= (3 if threshold else 2):
        return False
    pending = [root/"runs"/r for r in live if not (root/"runs"/r/"result"/"cohort.json").exists()]
    if not pending:
        return True
    if not threshold or len(pending) > 1:
        return False
    path = pending[0]/"status.json"
    if not path.is_file():
        return False
    status = read(path)
    return (status["status"] == "running" and status["stage"] == "generation"
            and status["done"] > 0 and 0 <= status["total"] - status["done"] <= threshold)


def _scheduler(root, folder, args, plan, state, owner):
    path = folder / "state.json"
    batches = state["batches"]
    active = {}

    def record(event, batch=None):
        state["updated"] = utc()
        state["accepted"] = {l:sum(len(b.get("accepted", {}).get(l, [])) for b in batches) for l in LANGS}
        save(path, state)
        print(state["updated"], event, batch["id"] if batch else "", state["accepted"], flush=True)

    def launch(b, kind):
        require(shutil.disk_usage(root).free > (1 if args.synthetic else 5) * 2**30, "Low free disk")
        run = b["id"]
        if kind == "primary":
            data = batch_inputs(root, b, args.catalog)
            argv = [ROOT / "run.py", "start", "--dataset", data, "--run", run, "--workspace", root,
                    "--config", PROFILE, "--foreground"]
            if args.synthetic:
                argv.append("--synthetic")
        else:
            argv = ["-m", "series.run", "post", "--workspace", root, "--id", args.id, "--batch", run]
        b["status"] = kind
        record("starting " + kind, b)
        p = _spawn(argv, folder / "logs" / (run+"-"+kind+".log"), owner if kind=="primary" else None)
        active[run] = (b, kind, p)
        b["pid"] = p.pid
        record("started " + kind, b)

    def settle(run, rc):
        b, kind, _ = active.pop(run)
        b.pop("pid", None)
        require(rc == 0, f"{run} {kind} exit {rc}, see worker log")
        if kind == "primary":
            valid = proof(root, b, args.synthetic)
            seal(folder / "verified" / (run + ".json"), valid)
            b.update(accepted=valid["accepted"], status="verified", archive=valid["zip_sha256"])
        else:
            data = read(folder / "observations" / (run + ".json"))
            require(len(data["articles"]) == 2*sum(map(len,b["accepted"].values())), "Incomplete worker")
            b.update(digest=digest(data), status="done", finished=utc())
        record(b["status"], b)

    state["status"] = "running"
    record("controller")
    try:
        while True:
            for run, (_, _, worker) in list(active.items()):
                if worker.poll() is not None:
                    settle(run, worker.returncode)
            backlog = [b for b in batches if b["status"] != "done"]
            ready = [b for b in backlog if "accepted" in b and b["id"] not in active]
            if ready and not any(k=="post" for _,k,_ in active.values()):
                launch(ready[0], "post")
            live = [r for r, (_,k,_) in active.items() if k=="primary"]
            if ready_for_next(root, live, plan["tail_threshold"]):
                waiting = [b for b in backlog if "accepted" not in b and b["id"] not in active]
                if waiting:
                    launch(waiting[0], "primary")
                elif len(backlog) < 4:
                    new = next_batch(plan, batches)
                    if new:
                        batches.append(new)
                        record("assigned", new)
                        launch(new, "primary")
            if not active:
                require(all(b["status"]=="done" for b in batches), "Incomplete worker state")
                require(all(state["accepted"][l] == plan["target"] for l in LANGS), "Catalog exhausted")
                publish(folder, plan, batches, True)
                state.update(status="complete", published=len(batches))
                record("complete")
                return
            done = next((i for i,b in enumerate(batches) if b["status"]!="done"), len(batches))
            if done and (done==1 or done%10==0) and done > state.get("published",0):
                if all(any(b["accepted"][l] for b in batches[:done]) for l in LANGS):
                    publish(folder, plan, batches[:done], False)
                    state["published"] = done
                    record("interim report")
            time.sleep(2)
    except BaseException:
        state["status"] = "draining"
        record("failure, finishing already launched workers")
        for run, (_, _, worker) in list(active.items()):
            try:
                settle(run, worker.wait())
            except Exception:
                traceback.print_exc()
        state["status"] = "stopped"
        record("manual review required")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    post = commands.add_parser("post")
    for mode in (start, post):
        mode.add_argument("--id", required=True, type=identifier)
        mode.add_argument("--workspace", type=Path, default=ROOT)
    post.add_argument("--batch", required=True, type=identifier)
    start.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    start.add_argument("--target", required=True, type=int, help="accepted pairs per language")
    start.add_argument("--seed", required=True, type=int)
    start.add_argument("--exclude", action="append", help="previous completed series, repeatable")
    start.add_argument("--synthetic", action="store_true")
    start.add_argument("--overlap-tail", action="store_true",
                       help="Linux only: allow a second batch while up to five documents finish, shared 20 slots")
    args = parser.parse_args()
    environment()
    root = args.workspace.resolve()
    folder = root / "studies" / args.id
    if args.command == "post":
        saved = read(folder / "plan.json")
        state = read(folder / "state.json")
        require(state["plan"] == digest(saved), "Plan changed")
        batch, = [b for b in state["batches"] if b["id"] == args.batch and b["status"] == "post"]
        finish_batch(root, folder, batch, saved["synthetic"])
        return
    from .resources import monitor
    args.catalog = args.catalog.resolve()
    with lock(root / ".runtime" / "series.lock"):
        plan = plan_for(root, args, folder)
        seal(folder / "plan.json", plan)
        path = folder / "state.json"
        state = read(path) if path.exists() else dict(plan=digest(plan), batches=[], created=utc())
        require(state["plan"] == digest(plan), "Plan changed")
        if state.get("status") == "complete":
            manifest = read(folder / "finished.json")
            require(manifest["selected"] == digest(read(folder/"selected.json")), "Selection changed")
            for name, value in manifest["report_hashes"].items():
                require(value == filehash(folder/"reports"/name), "Changed report")
            for b in state["batches"]:
                require(b["archive"] == filehash(root/"exports"/(b["id"]+".zip")), "Changed ZIP")
            print("Already finished, hashes verified", state["accepted"])
            return
        guard = nullcontext()
        if args.overlap_tail and not args.synthetic:
            require(sys.platform.startswith("linux"), "Batch overlap needs the Linux request limiter")
            from generation.slots import dispatcher
            guard = dispatcher()
        with guard as owner, monitor(folder / "resources"):
            _scheduler(root, folder, args, plan, state, owner)


if __name__ == "__main__":
    main()
