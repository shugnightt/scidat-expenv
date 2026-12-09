"""Stages for a frozen, resumable independent reproduction."""
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, time_ns

from pipeline.io import canonical, filehash, hexdigest, read, save, write_bytes
from .sampling import catalog, checked_manifest, prepare_dataset, seed_for, stream_jsonl

PACKAGE = Path(__file__).resolve().parent
METRICS = ("kl_tts", "phd_human", "phd_machine", "delta_shift", "kl_shuffle")
FINAL_METRICS = (*METRICS, "mle")
TOPOLOGY, SHIFTS = METRICS[:3], METRICS[3:]
PROGRESS_INTERVAL_SECONDS = 30


def progress(run, stage, event, **details):
    record = {"run": run.name, "pid": os.getpid(),
              "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "stage": stage, "event": event, **details}
    save(run / "progress.json", record)
    print(json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)


def code_identity():
    root = PACKAGE.parent
    files = [p for p in PACKAGE.glob("*.py") if not p.name.startswith("report")]
    files.append(PACKAGE/"source-revisions.json")
    for folder in ("measurement", "transforms"):
        files.extend(p for p in (root / folder).glob("*.py") if not p.name.startswith("test_"))
        files.extend((root / folder).glob("*.json"))
    files.extend(root / path for path in ("pipeline/io.py", "pipeline/profiling.py", "pipeline/analysis.py",
                                          "pipeline/analysis-defaults.json"))
    hashes = {p.relative_to(root).as_posix(): filehash(p) for p in sorted(files)}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    return {"git_head": git.stdout.strip() or None, "files": hashes, "sha256": hexdigest(canonical(hashes))}


def effective_config(path, datasets, mode, backend):
    from . import shifts, topology
    cfg = read(path)
    if "selection" in cfg:
        from .benchmark import configuration
        return configuration(cfg, datasets, mode, backend)
    if set(cfg) != {"protocol_id", "seed", "per_class", "split", "topology", "shifts", "encoder"}:
        raise ValueError("Unexpected or missing protocol.json keys")
    if not isinstance(cfg["protocol_id"], str) or not cfg["protocol_id"] or type(cfg["seed"]) is not int:
        raise ValueError("Invalid protocol ID or seed")
    if type(cfg["per_class"]) is not int or cfg["per_class"] != 500 or cfg["split"] != "test":
        raise ValueError("The paper comparison requires 500 per class from test")
    if mode == "smoke":
        cfg["per_class"] = 2
    if mode == "research" and backend != "live":
        raise ValueError("Research requires the real encoders")
    for name, defaults in (("topology", topology.default_config()), ("shifts", shifts.DEFAULTS)):
        if not isinstance(cfg[name], dict) or set(cfg[name]) - set(defaults):
            raise ValueError(f"Unknown settings in {name}")
        cfg[name] = {**defaults, **cfg[name]}
    return {**cfg, "schema": 1, "datasets": datasets, "mode": mode, "backend": backend}


def initialize(run, path, datasets, mode, backend):
    cfg = effective_config(path, datasets, mode, backend)
    target = run / "config.json"
    if target.exists():
        if checked_config(run) != cfg:
            raise ValueError("Run ID already has a different configuration. Choose a new ID")
        verify_code(run)
    else:
        if any(p.name not in {".lock", "code.json"} for p in run.iterdir()):
            raise ValueError("Target contains existing files without an experiment configuration")
        save(run / "code.json", {**code_identity(), "config_sha256": hexdigest(canonical(cfg))})
        save(target, cfg)
    return cfg


def checked_config(run):
    cfg = read(run / "config.json")
    if hexdigest(canonical(cfg)) != read(run / "code.json")["config_sha256"]:
        raise ValueError("Frozen experiment configuration failed verification")
    return cfg


def verify_code(run):
    if read(run / "code.json")["sha256"] != code_identity()["sha256"]:
        raise ValueError("Computational code differs from the frozen version. Choose a new run ID")


def prepare(run, cfg, data_root, selected):
    failures = {}
    for slug in selected:
        dest = run / "datasets" / slug
        started = monotonic()
        progress(run, "prepare", "started", dataset=slug)
        sample_count = 0
        status = "unavailable"
        try:
            manifest = prepare_dataset(slug, data_root / slug, dest, cfg)
            status = manifest["status"]
            sample_count = len(manifest["documents"])
            if manifest["issues"]:
                failures[slug] = manifest["issues"]
        except Exception as exc:
            # A damaged release (CSV/Parquet/archive errors have different
            # exception types) is local to this dataset. A changed sealed input
            # is a run identity conflict and must stop a resume attempt.
            if (dest / "manifest.json").exists():
                raise
            failures[slug] = [f"{type(exc).__name__}: {exc}"]
        save(dest / "prepare-status.json", {"issues": failures.get(slug, [])})
        progress(run, "prepare", "finished", dataset=slug, status=status,
                 documents=sample_count, issues=failures.get(slug, []), elapsed_seconds=round(monotonic() - started, 3))
    return failures


def freeze_environment(run, cfg):
    from .encoders import encoder_manifest
    env = encoder_manifest(cfg["encoder"], synthetic=cfg["backend"] == "synthetic")
    target = run / "environment.json"
    if target.exists() and read(target) != env:
        raise ValueError("Model or execution environment differs from the frozen record. Choose a new run ID")
    save(target, env)
    return hexdigest(canonical({"config": cfg, "code": read(run / "code.json")["sha256"], "environment": env}))


def cache_file(dest, row, metric):
    return dest / "cache" / f"{row['order']:06d}" / (metric + ".json")


def cache_key(signature, manifest, row, metric):
    return hexdigest(canonical([signature, manifest["sample_sha256"], row["order"], row["id"],
                                row["text_sha256"], metric]))


class InvalidCheckpoint(ValueError):
    pass


def cached(path, key):
    if not path.exists():
        return None
    try:
        record = read(path)
        result = record["result"]
        if not isinstance(result, dict) or record["key"] != key or hexdigest(canonical(result)) != record["sha256"]:
            raise ValueError("Wrong checkpoint key or result hash")
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidCheckpoint(f"Incompatible or damaged document cache: {path}") from exc
    return result


def applicable(metric, row):
    return not metric.startswith("phd_") or metric == "phd_" + row["label"]


def partition_result(output, metric):
    if metric == "kl_tts":
        return {k:v for k,v in output.items() if not k.startswith("phd")}
    if metric.startswith("phd_"):
        return {k:v for k,v in output.items() if k.startswith("phd") or k == "token_coverage"}
    prefix = "perturb" if metric == "delta_shift" else "shuffl"
    return {k:v for k,v in output.items() if k.startswith(prefix) or k == "shift_original_encoding"}


def document_results(engine, group, cfg, row, pending, seed):
    def compute(wanted):
        if group == TOPOLOGY:
            return topology_document(engine, row["text"], wanted, cfg["topology"], seed)
        return engine.measure(row["text"], row["language"], seed, wanted)

    from .topology import topology_document
    try:
        output = compute(pending)
    except Exception as exc:
        if len(pending) == 1:
            return {}, {next(iter(pending)): f"{type(exc).__name__}: {exc}"}
        # A missing dictionary or a failed geometric fit must not discard an
        # independent measurement from the same document. Retry separately.
        completed, errors = {}, {}
        for metric in pending:
            try:
                completed[metric] = partition_result(compute([metric]), metric)
            except Exception as one_error:
                errors[metric] = f"{type(one_error).__name__}: {one_error}"
        return completed, errors
    return {metric: partition_result(output, metric) for metric in pending}, {}


def measure(run, cfg, selected, metrics):
    if cfg.get("schema") == 2:
        from .benchmark import measure_tracks
        return measure_tracks(run, cfg, selected, metrics)
    from . import shifts, topology
    signature = freeze_environment(run, cfg)
    synthetic = cfg["backend"] == "synthetic"
    statusfile = run / "measurement-status.json"
    state = read(statusfile) if statusfile.is_file() else {}
    jobs = {}
    for slug in selected:
        dest = run / "datasets" / slug
        if not (dest / "manifest.json").exists():
            continue
        manifest = checked_manifest(dest)
        if manifest["status"] != "prepared":
            continue
        entry = state.setdefault(slug, {"requested": [], "errors": {}})
        entry["requested"] = [m for m in METRICS if m in set(entry["requested"]) | set(metrics)]
        for metric in metrics:
            entry["errors"].pop(metric, None)
        jobs[slug] = (dest, manifest)
    save(statusfile, state)
    for group in (TOPOLOGY, SHIFTS):
        wanted = [m for m in metrics if m in group]
        if not wanted:
            continue
        stage = "topology" if group == TOPOLOGY else "shifts"
        with ExitStack() as stack:
            engine = None
            load_error = None
            for slug, (dest, manifest) in jobs.items():
                started = last_report = monotonic()
                total = len(manifest["documents"])
                counts = {"checkpoints_cached": 0, "checkpoints_written": 0, "checkpoints_failed": 0,
                          "documents_attempted": 0, "characters_attempted": 0, "windows_written": 0,
                          "checkpoint_bytes_written": 0}
                progress(run, stage, "started", dataset=slug, metrics=wanted, documents_total=total)
                for processed, row in enumerate(stream_jsonl(dest / "sample.jsonl"), 1):
                    pending = {}
                    for metric in wanted:
                        if applicable(metric, row):
                            key = cache_key(signature, manifest, row, metric)
                            path = cache_file(dest, row, metric)
                            try:
                                result = cached(path, key)
                            except InvalidCheckpoint:
                                preserved = path.with_suffix(f".damaged-{time_ns()}")
                                path.rename(preserved)
                                progress(run, stage, "checkpoint_damaged", dataset=slug, metric=metric,
                                         document_order=row["order"], preserved_file=str(preserved))
                                result = None
                            if result is None:
                                pending[metric] = key
                            else:
                                counts["checkpoints_cached"] += 1
                    if pending:
                        counts["documents_attempted"] += 1
                        counts["characters_attempted"] += len(row["text"])
                        try:
                            if engine is None:
                                if load_error:
                                    raise RuntimeError(load_error)
                                try:
                                    progress(run, stage, "engine_loading", dataset=slug)
                                    context = (topology.open_topology(cfg["topology"], cfg["encoder"], synthetic=synthetic)
                                               if group == TOPOLOGY else shifts.ShiftEngine(
                                                   cfg["shifts"], encoder_options=cfg["encoder"], synthetic=synthetic))
                                    engine = stack.enter_context(context)
                                except Exception as exc:
                                    load_error = f"{type(exc).__name__}: {exc}"
                                    progress(run, stage, "engine_failed", dataset=slug, reason=load_error)
                                    raise
                            doc_seed = seed_for(cfg["seed"], slug, row["label"], row["id"])
                            completed, errors = document_results(engine, group, cfg, row, pending, doc_seed)
                        except Exception as exc:
                            completed = {}
                            errors = {metric: f"{type(exc).__name__}: {exc}" for metric in pending}
                        for metric, cause in errors.items():
                            state[slug]["errors"].setdefault(metric, {})[row["id"]] = cause
                            error_path = cache_file(dest, row, metric).with_suffix(".error.json")
                            save(error_path, {"key": pending[metric], "document": row["id"], "reason": cause})
                        for metric, part in completed.items():
                            path = cache_file(dest, row, metric)
                            save(path, {"key": pending[metric], "sha256": hexdigest(canonical(part)), "result": part})
                            path.with_suffix(".error.json").unlink(missing_ok=True)
                            counts["checkpoint_bytes_written"] += path.stat().st_size
                            counts["windows_written"] += len(part.get("windows", ()))
                        counts["checkpoints_failed"] += len(errors)
                        counts["checkpoints_written"] += len(completed)
                    now = monotonic()
                    if processed in (1, total) or now - last_report >= PROGRESS_INTERVAL_SECONDS:
                        save(statusfile, state)
                        progress(run, stage, "finished" if processed == total else "checkpoint", dataset=slug,
                                 documents_processed=processed, documents_total=total,
                                 elapsed_seconds=round(now - started, 3), **counts)
                        last_report = now
    return state


def summarize(run, cfg):
    if cfg.get("schema") == 2:
        from .benchmark import summarize_tracks
        return summarize_tracks(run, cfg)
    from . import shifts, topology
    statepath = run / "measurement-status.json"
    state = read(statepath) if statepath.exists() else {}
    env = read(run / "environment.json") if (run / "environment.json").exists() else None
    code = read(run / "code.json")
    signature = hexdigest(canonical({"config": cfg, "code": code["sha256"], "environment": env}))
    summary = {"mode": cfg["mode"], "backend": cfg["backend"], "datasets": {},
               "protocol_id": cfg["protocol_id"], "code_sha256": code["sha256"], "git_head": code["git_head"]}
    for slug in cfg["datasets"]:
        dest = run / "datasets" / slug
        meta = catalog()[slug]
        entry = {"name": meta["name"], "source": meta, "status": "unavailable",
                 "statistics": {}, "metrics": {}, "issues": []}
        summary["datasets"][slug] = entry
        if (dest / "prepare-status.json").is_file():
            entry["issues"] = read(dest / "prepare-status.json")["issues"]
        if not (dest / "manifest.json").is_file():
            continue
        manifest = checked_manifest(dest)
        entry.update(status=manifest["status"], source={**meta, **manifest["source"]},
                     statistics=manifest["statistics"], sample_sha256=manifest["sample_sha256"])
        if manifest["status"] != "prepared":
            continue
        request = state.get(slug, {})
        wanted = request.get("requested", [])
        incomplete = set()
        rows = []
        for row in manifest["documents"]:
            doc = dict(row)
            for metric in wanted:
                if not applicable(metric, row):
                    continue
                result = cached(cache_file(dest, row, metric), cache_key(signature, manifest, row, metric))
                if result is None:
                    incomplete.add(metric)
                    error_path = cache_file(dest, row, metric).with_suffix(".error.json")
                    if error_path.exists():
                        error = read(error_path)
                        if error["key"] != cache_key(signature, manifest, row, metric):
                            raise ValueError(f"Incompatible error record: {error_path}")
                        doc[metric + "_error"] = error["reason"]
                    else:
                        doc[metric + "_error"] = "pending"
                else:
                    for key in ("tts", "phd", "perturb_shift", "shuffle_shift", "tts_reason",
                                "phd_reason", "perturb_reason", "shuffle_reason"):
                        if key in result:
                            doc[key] = result[key]
            rows.append(doc)
        measures = {}
        if set(TOPOLOGY) & set(wanted):
            measures.update(topology.aggregate_topology(rows, cfg["topology"]))
        if set(SHIFTS) & set(wanted):
            measures.update(shifts.aggregate_shifts(rows, epsilon=cfg["shifts"]["shuffle_epsilon"]))
        entry["coverage"] = {}
        for metric, field in zip(METRICS, ("tts", "phd", "phd", "perturb_shift", "shuffle_shift")):
            selected = [r for r in rows if applicable(metric, r)]
            entry["coverage"][metric] = {"selected": len(selected),
                                         "defined": sum(r.get(field) is not None for r in selected),
                                         "unfinished": sum(metric + "_error" in r for r in selected)}
            if metric not in wanted or metric in incomplete:
                measures[metric] = None
                if metric == "delta_shift":
                    measures["delta_shift_abs"] = None
        for metric in sorted(incomplete):
            entry["issues"].append(f"{metric}: {entry['coverage'][metric]['unfinished']} pending/failed; see documents.jsonl")
        entry["requested_metrics"] = wanted
        entry["metrics"] = measures
        entry["status"] = ("incomplete" if incomplete else "measured" if wanted else "prepared")
        path = dest / "documents.jsonl"
        write_bytes(path, b"".join(canonical(r)+b"\n" for r in rows))
        entry["documents_sha256"] = filehash(path)
    summary["summary_sha256"] = hexdigest(canonical(summary))
    save(run / "summary.json", summary)
    return summary


def frozen_summary(run):
    summary = read(run / "summary.json")
    unsigned = {key: value for key, value in summary.items() if key != "summary_sha256"}
    if summary.get("summary_sha256") != hexdigest(canonical(unsigned)):
        raise ValueError("Frozen summary failed verification. Rebuild with summarize")
    return summary
