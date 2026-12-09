"""CLI for independent dataset-quality reproduction. See research_reproduction/README.md."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import monotonic

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

from pipeline.io import filehash, identifier, lock
from . import experiment
from .sampling import catalog
from .smoke import fixture


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="Print source metadata in publication order")
    for name in ("prepare", "measure", "summarize", "report", "run", "smoke"):
        sub = commands.add_parser(name)
        sub.add_argument("--run", required=True, help="Immutable experiment ID")
        sub.add_argument("--output-root", type=Path, default=Path("reproduction-runs"))
        if name in ("prepare", "run", "smoke"):
            sub.add_argument("--config", type=Path, default=experiment.PACKAGE / "protocol.json")
        if name in ("prepare", "run"):
            sub.add_argument("--data-root", type=Path, default=Path("reproduction-data"))
        if name in ("prepare", "measure", "run", "smoke"):
            sub.add_argument("--dataset", action="append", choices=catalog(),
                             help="Select one corpus (repeat for more). Defaults to all in scope")
        if name in ("measure", "run", "smoke"):
            sub.add_argument("--metric", action="append", choices=experiment.FINAL_METRICS,
                             help="Select a metric (repeat for more). Defaults to the full protocol")
        if name == "smoke":
            sub.add_argument("--live", action="store_true", help="Use verified pretrained weights on tiny fixtures")
    return parser.parse_args()


def execute(args):
    started = monotonic()
    available = catalog()
    if args.command == "catalog":
        print(json.dumps(available, ensure_ascii=False, indent=2))
        return 0
    run = args.output_root / identifier(args.run)
    if args.command in ("measure", "summarize", "report") and not (run / "config.json").exists():
        raise ValueError(f"No prepared run at {run}")
    with lock(run / ".lock"):
        command = args.command
        if command in ("prepare", "run", "smoke"):
            smoke = command == "smoke"
            candidates = ["llmtrace-en", "llmtrace-ru"] if smoke else list(available)
            if set(args.dataset or ()) - set(candidates):
                raise ValueError("Smoke uses only its two named language fixtures")
            selected = [k for k in candidates if not args.dataset or k in args.dataset]
            cfg = experiment.initialize(run, args.config, selected, "smoke" if smoke else "research",
                                        "synthetic" if smoke and not args.live else "live")
            experiment.progress(run, command, "started", datasets=selected, backend=cfg["backend"])
            if smoke:
                root = run / "fixtures"
                for slug in selected:
                    fixture(root, slug)
            else:
                root = args.data_root
            experiment.prepare(run, cfg, root, selected)
        else:
            cfg = experiment.checked_config(run)
            selected = getattr(args, "dataset", None) or cfg["datasets"]
            if set(selected) - set(cfg["datasets"]):
                raise ValueError("Dataset is outside this run's frozen selection")
            experiment.progress(run, command, "started", datasets=selected, backend=cfg["backend"])
            if command == "summarize":
                experiment.verify_code(run)
        if command in ("run", "smoke", "measure"):
            experiment.verify_code(run)
            if any((run / "datasets" / slug / "manifest.json").is_file() for slug in selected):
                defaults = experiment.FINAL_METRICS if cfg.get("schema") == 2 else experiment.METRICS
                if set(args.metric or ()) - set(defaults):
                    raise ValueError("Metric outside the selected protocol")
                experiment.measure(run, cfg, selected, args.metric or defaults)
        if command != "report":
            experiment.progress(run, "summarize", "started")
            summary = experiment.summarize(run, cfg)
        else:
            summary = experiment.frozen_summary(run)
        if command in ("report", "run", "smoke"):
            experiment.progress(run, "report", "started")
            from .report import build_report
            for slug, result in summary["datasets"].items():
                expected = result.get("documents_sha256")
                if expected and filehash(run / "datasets" / slug / "documents.jsonl") != expected:
                    raise ValueError(f"{slug} documents no longer match the aggregate")
            path = build_report(run)
            print(path.resolve())
        for slug in selected:
            item = summary["datasets"][slug]
            print(f"{slug}: {item['status']}", *item["issues"], sep="  ")
        code = 2 if command != "report" and any(
            summary["datasets"][s]["status"] in {"unavailable", "ineligible", "incomplete"} for s in selected) else 0
        experiment.progress(run, command, "finished", exit_code=code, elapsed_seconds=round(monotonic() - started, 3),
                            dataset_statuses={slug: summary["datasets"][slug]["status"] for slug in selected})
        return code


def main():
    try:
        return execute(parse())
    except (ValueError, KeyError, RuntimeError, FileNotFoundError, ImportError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
