"""Verify, measure and seal one frozen supplementary English panel, never an official test.

Run with the deployed measurement checkout on PYTHONPATH. --check-only is read-only
and does not touch CUDA. Exit 75 means the shared, nonblocking lock was occupied.
During the active dispatcher use supplementary_idle.py, which adds a generation guard.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path

from measurement import engine
from measurement.profiles import metric_profiles
from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save, write_bytes
from research_protocol.assessment import ensure, statistics
from research_protocol.benchmark_audit import check_summary, same
from research_reproduction import benchmark, experiment, export
from research_reproduction.sampling import checked_manifest, stream_jsonl

SCOPE = "supplementary-17-v1"
SPLITS = {"ghostbuster": "unspecified", "mgtbench": "unspecified", "m4": "unspecified",
          "pan24": "bootstrap", "dagpap22": "train"}
V10_SIGNATURE = "74c921820964a481433b72f6b34c9502601608d619f555aa796247459087c261"
FINAL = experiment.FINAL_METRICS
METHOD = Path("measurement-checkpoints/method.json")


def frozen(run, anchor):
    """Validate identities, not only the counts in the summary."""
    identifier(run.name)
    cfg = experiment.checked_config(run)
    experiment.verify_code(run)
    code = read(run / "code.json")
    seal = read(run / "freeze.json")
    ensure(code["sha256"] == hexdigest(canonical(code["files"])) == seal["code_sha256"]
           and seal["config_sha256"] == code["config_sha256"], "Freeze identity")
    slug, = cfg["datasets"]
    ensure(slug in SPLITS and cfg["split"] == SPLITS[slug] and cfg["protocol_id"].startswith(SCOPE)
           and cfg["selection"] == "official-ru-en-v2" and cfg["schema"] == 2
           and cfg["mode"] == "research" and cfg["backend"] == "live"
           and cfg["seed"] == 42 and cfg["per_class"] == 500, "Supplementary protocol")
    folder = run / "datasets" / slug
    manifest = checked_manifest(folder)
    ensure(manifest["manifest_sha256"] == seal["manifest_sha256"]
           and manifest["dataset"] == slug and manifest["status"] == "prepared"
           and manifest["statistics"]["selection_scope"] == SCOPE
           and manifest["split"] == cfg["split"] and manifest["per_class"] == 500
           and manifest["seed"] == cfg["selection_seed"] and manifest["seed"] in (42, 20261213),
           "Unregistered panel")
    docs = manifest["documents"]
    ensure(Counter(r["label"] for r in docs) == {"human": 500, "machine": 500}
           and len({r["id"] for r in docs}) == len({r["text_sha256"] for r in docs}) == 1000
           and all(r["id"] and r["split"] == cfg["split"] and r["language"] == "en"
                   and r["order"] == i for i, r in enumerate(docs)), "Sample membership")
    # This also checks all manifest fields against the original sample, including each text SHA.
    ensure(all(r["text"].strip() for r in benchmark._observations(folder, manifest)), "Blank text")
    method = read(anchor / METHOD)
    profiles = read(anchor / "conditions.json")["metric_profiles"]
    ensure(engine.digest(method) == V10_SIGNATURE and method["mode"] == "live"
           and method["metrics"] == sorted(FINAL) and method["settings"] == engine.configuration(cfg)
           and method["transformations"] == cfg["transforms"]
           and canonical(metric_profiles(cfg)) == canonical(profiles), "V10 method mismatch")
    ensure(all(filehash(engine.MODULE / name) == digest for name, digest in method["code_sha256"].items()),
           "V10 measurement code drift")
    return cfg, manifest, method, profiles


def raw_rows(folder, manifest, state):
    """Rebuild scalars from shards, preserving native splits and scientific missing values."""
    ensure(state["manifest_sha256"] == manifest["manifest_sha256"] and not state["errors"]
           and set(state["requested"]) == set(state["shards"]) == set(FINAL), "Incomplete measurement")
    ensure(engine.digest(read(folder / METHOD)) == V10_SIGNATURE, "Method changed during measurement")
    docs = [dict(doc, source_id=manifest["dataset"] + "/" + doc["id"], lang=doc["language"],
                 origin="human" if doc["label"] == "human" else "generated")
            for doc in manifest["documents"]]
    for metric, checksum in state["shards"].items():
        path = folder / "observations" / (metric + ".jsonl")
        ensure(filehash(path) == checksum, "Shard integrity " + metric)
        field = benchmark.FIELDS[metric]
        group = (d for d in docs if not metric.startswith("phd_") or metric == "phd_" + d["label"])
        for doc, row in zip(group, stream_jsonl(path), strict=True):
            ensure(row["measurement_signature"] == V10_SIGNATURE
                   and all(doc[k] == row[k] for k in ("source_id", "origin", "text_sha256")), "Row identity")
            doc[field] = row[field]
            if metric == "kl_tts":
                t, w = row["token_coverage"], row["window_coverage"]
                ensure(t["input_sha256"] == doc["text_sha256"]
                       and t["tokens_covered"] == t["n_tokens"] == w["n_tokens"]
                       and w["covered"] == (w["n_tokens"] if w["n_windows"] else 0), "TTS coverage")
            if metric in {"delta_shift", "kl_shuffle"}:
                main = row["shift_profiles"]["main"]
                coverage = main["e5_coverage"]
                ensure(doc.setdefault("profile", main["signature"]) == main["signature"]
                       and doc.setdefault("transformation", row["transformation_signature"])
                       == row["transformation_signature"] and same(main[field], row[field]), "Shift identity")
                channel = "perturbed" if field == "perturbation" else "shuffled"
                ensure(coverage["original"]["input_sha256"] == doc["text_sha256"]
                       and (row[field] is None or channel in coverage)
                       and all(c["tokens_covered"] == c["n_tokens"] for c in coverage.values()), "E5 coverage")
    return docs


def audit(run, manifest, profiles, summary):
    slug = manifest["dataset"]
    state = read(run / "measurement-status.json")[slug]
    rows = raw_rows(run / "datasets" / slug, manifest, state)
    entry = summary["datasets"][slug]
    ensure(entry["status"] == "measured" and entry["observation_sha256"] == state["shards"]
           and entry["manifest_sha256"] == manifest["manifest_sha256"]
           and entry["sample_sha256"] == manifest["sample_sha256"]
           and canonical(summary["profiles"]) == canonical(profiles), "Summary identity")
    full = statistics(rows)
    ensure(check_summary(run, slug, {"ALL": full}), "Missing summary")
    common = [r for r in rows if all(r[k] is not None for k in ("tts", "perturbation", "shuffle"))]
    # Keep every complete observation. Only KL_shuffle balances the two independent classes.
    return dict(scope=SCOPE, dataset=slug, split=manifest["split"], selection_seed=manifest["seed"],
                freeze_sha256=filehash(run / "freeze.json"), summary_sha256=summary["summary_sha256"],
                measurement_signature=V10_SIGNATURE, profiles={k:v["sha256"] for k,v in profiles.items()},
                full=full, common=statistics(common),
                common_ids_sha256=hexdigest(canonical([r["source_id"] for r in common])))


def render(run, result):
    from research_reproduction.report import build_report
    index = build_report(run)
    page = index.read_text(encoding="utf-8").replace("Состав официальных тестов", "Состав выборки")
    note = (f'<p><strong>Дополнительная выборка {result["dataset"]} · {result["split"]}.</strong> '
            f'Отбор с seed {result["selection_seed"]}. Принадлежность официальному тесту не установлена. '
            'Для расчёта порогов выборка исключена. <a href="supplementary-audit.json">'
            'Результаты на доступном и общем составе</a>.</p>')
    write_bytes(index, page.replace("</h1>", "</h1>" + note, 1).encode())
    save(index.parent / "supplementary-audit.json", result)
    provenance = index.parent / "report-provenance.json"
    save(provenance, {**read(provenance), "supplementary_runner_sha256": filehash(Path(__file__))})


def execute(run, anchor, shared_lock, check_only=False, prefill=None):
    cfg, manifest, method, profiles = frozen(run, anchor)
    slug = manifest["dataset"]
    if check_only:
        print(slug, "frozen", manifest["manifest_sha256"], flush=True)
        return 0
    archive = run.parent / (run.name + ".zip")
    receipt = archive.with_suffix(".receipt.json")
    with ExitStack() as locks:
        try:
            locks.enter_context(lock(shared_lock))
            locks.enter_context(lock(run / ".supplementary.lock"))
        except RuntimeError as err:
            print("busy", err, flush=True)
            return 75
        with lock(run / ".lock"):
            if not (run / "summary.json").exists():
                ensure(not archive.exists() and not receipt.exists(), "Detached release already exists")
                from run import runtime_environment
                runtime_environment(False)
                expected = engine.identity(engine.configuration(cfg), False)
                expected.update(metrics=sorted(FINAL), transformations=cfg["transforms"])
                ensure(expected == method, "Runtime differs from V10")
                state_file = run / "measurement-status.json"
                state = read(state_file).get(slug, {}) if state_file.exists() else {}
                if not state.get("shards"):
                    if prefill is not None and not prefill(run, cfg, manifest):
                        return 75
                    experiment.measure(run, cfg, [slug], FINAL)
                # Never silently combine a fallback measurement of one metric with the full method.
                raw_rows(run / "datasets" / slug, manifest, read(state_file)[slug])
                experiment.summarize(run, cfg)
            summary = experiment.frozen_summary(run)
            result = audit(run, manifest, profiles, summary)
            if not archive.exists():
                ensure(not receipt.exists(), "Detached release receipt")
                render(run, result)
        if not archive.exists():
            export.build(run, archive, 0)
        with export.verified_benchmark(archive, receipt) as (z, proof, packed, _):
            ensure(proof["pipeline_exit_code"] == 0 and proof["run_id"] == run.name
                   and packed == summary and json.loads(z.read("report/supplementary-audit.json")) == result,
                   "Archive belongs to a different measurement")
            rows = export.verified_documents(z, slug, packed["datasets"][slug])
            for doc, row in zip(manifest["documents"], rows, strict=True):
                ensure(all(row[k] == v for k,v in doc.items()), "Archived document mismatch")
            print(slug, "verified", proof["sha256"], flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "anchor", "lock"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    return execute(args.run.resolve(strict=True), args.anchor.resolve(strict=True),
                   args.lock.expanduser(), args.check_only)


if __name__ == "__main__":
    raise SystemExit(main())
