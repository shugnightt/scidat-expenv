"""Independent draw of the same official test sets; keep all scientific seeds at 42."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

SEED = 20261213
REGISTER = ("registered-official-a-v1", "registered-official-b-v1")


def run_track(root, slug, calculate):
    from pipeline.io import canonical, hexdigest, identifier, lock, read, save, filehash
    from research_reproduction import experiment
    from research_reproduction.export import build, verified_benchmark, verified_documents
    from research_reproduction.sampling import checked_manifest
    from .assessment import ensure
    from .benchmark_audit import inspect, display

    area = root / 'external/runs'
    key = identifier(slug)
    originals = [area / k for k in REGISTER if (area / k / 'datasets' / key / 'manifest.json').exists()]
    ensure(len(originals) == 1, "Registration must be unique")
    origin, = originals
    first = checked_manifest(origin / "datasets" / key)
    ensure(first['seed'] == 42 and first["per_class"] == 500 and first['status'] == "prepared", "First draw")
    # Use the registered measurement configuration and only change the rank seed at selection time.
    ref = experiment.checked_config(origin)
    ensure(ref['schema'] == 2 and ref['mode'] == 'research' and ref["backend"] == "live"
           and ref["seed"] == 42 and ref["measurement"]["seed"] == ref["transforms"]["seed"] == 42, "Method")
    cfg = dict(ref, datasets=[key], selection_seed=SEED, reference_manifest=first["manifest_sha256"],
               protocol_id=ref["protocol_id"] + "-draw-" + str(SEED))
    target = area / ("redraw-" + key + "-" + str(SEED) + "-v1")
    destination = target.with_suffix(".zip")
    out = root / "assessment/redraw" / key
    with lock(target / ".lock"):
        if (target / 'config.json').exists():
            ensure(experiment.checked_config(target) == cfg, "Draw configuration changed")
        else:
            ensure(not calculate, "Freeze selection before calculating")
            save(target / "code.json", dict(experiment.code_identity(), config_sha256=hexdigest(canonical(cfg))))
            save(target / "config.json", cfg)
        experiment.verify_code(target)
        if not calculate:
            problems = experiment.prepare(target, dict(cfg, seed=SEED), root / "external/sources", [key])
            ensure(not problems, "Registration issue: " + str(problems))
        sample = checked_manifest(target / "datasets" / key)
        ensure(sample['seed'] == SEED and sample["status"] == "prepared" and
               all(first[k] == sample[k] for k in ('selection', 'source_sha256', 'per_class', 'split'))
               and first["statistics"]["per_class_language_quota"] == sample["statistics"]["per_class_language_quota"]
               and first["statistics"]["eligible_test"] == sample["statistics"]["eligible_test"], "Test identity")
        prior = {r["text_sha256"]:r for r in first['documents']}
        overlap = Counter()
        for row in sample["documents"]:
            if row["text_sha256"] in prior:
                other = prior[row["text_sha256"]]
                ensure((row["label"], row["language"]) == (other["label"], other["language"]), "Label changed")
                overlap[row["label"]] += 1
        entry = dict(first=first["manifest_sha256"], second=sample["manifest_sha256"], overlap=overlap,
                     source_sha256=sample["source_sha256"], sample_sha256=sample["sample_sha256"],
                     changed_ids=sum(r["text_sha256"] in prior and prior[r["text_sha256"]]["id"] != r["id"]
                                     for r in sample["documents"]), n=len(sample["documents"]))
        seal = target / "draw.json"
        if calculate or seal.exists():
            ensure(read(seal) == entry, "Frozen redraw changed")
        else:
            save(seal, entry)
        print(key, "overlap", dict(overlap), "n", entry["n"], "digest", filehash(seal), flush=True)
        if not calculate:
            return
        if not destination.exists():
            state = experiment.measure(target, cfg, [key], experiment.FINAL_METRICS)
            ensure(not state[key]["errors"] and set(state[key]["shards"]) == set(experiment.FINAL_METRICS),
                   "Incomplete second draw")
            summary = experiment.summarize(target, cfg)
            ensure(summary["datasets"][key]["status"] == "measured", "Incomplete second draw summary")
            from research_reproduction.report import build_report
            build_report(target)
    if not destination.exists():
        build(target, destination, 0)
    with verified_benchmark(destination, destination.with_suffix(".receipt.json")) as (zipper, receipt, full, _):
        ensure(receipt["pipeline_exit_code"] == 0 and receipt["run_id"] == target.name, "Redo archive")
        docs = verified_documents(zipper, key, full["datasets"][key])
        ensure(len(docs) == entry["n"] and len(docs) == 1000, "Incomplete second draw archive")
    current = read(target / 'measurement-status.json')[key]
    stats = inspect(target, key, current, entry["second"], out, profiles=False)
    ensure(stats['checked_summary'], "Unverified second draw")
    display(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkout", type=Path, help="Checkout used to measure the main benchmarks")
    parser.add_argument("mode", choices=("freeze", "measure"))
    parser.add_argument("tracks", nargs='+')
    options = parser.parse_args()
    os.umask(0o077)
    root = options.root.resolve(strict=True)
    checkout = options.checkout.resolve(strict=True)
    if checkout.parent != (root / "code").resolve(strict=True):
        raise ValueError("Unexpected measurement checkout")
    sys.path.insert(0, str(checkout))
    os.chdir(checkout)
    import run
    run.runtime_environment(False)
    for slug in options.tracks:
        run_track(root, slug, options.mode == "measure")


if __name__ == "__main__":
    main()
