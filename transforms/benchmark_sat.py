"""Time pinned SaT models on the same frozen full documents and score approved excerpts."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from pathlib import Path
import time

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, read, safe_parts, save
from .sat import PROFILES, RUNTIME, assets_for, original_spans, runtime_identity, segmenter


def inventory(result):
    rows = []
    for pair in read(result / "cohort.json"):
        if pair["status"] != "ok":
            continue
        for origin, side, length in (("human", "source", "source_chars"), ("generated", "article", "generated_chars")):
            rows.append(dict(source_id=pair["source_id"], origin=origin, lang=pair["lang"],
                             path=pair[side + "_path"], sha256=pair[side + "_sha256"], chars=pair[length]))
    return rows


def panel(rows):
    selected = []
    for lang in ("ru", "en"):
        for origin in ("human", "generated"):
            group = sorted((r for r in rows if (r["lang"], r["origin"]) == (lang, origin)),
                           key=lambda r: (r["chars"], r["source_id"]))
            if len(group) < 3:
                raise ValueError(f"Three frozen texts are required in {lang}/{origin}")
            selected.extend(group[i] for i in (0, len(group)//2, len(group)-1))
    return selected


def load_texts(rows, root):
    texts = {}
    for row in rows:
        path = root.joinpath(*safe_parts(row["path"])).resolve()
        if not path.is_relative_to(root.resolve()) or filehash(path) != row["sha256"]:
            raise ValueError("Frozen article identity mismatch")
        text = path.read_bytes().decode("utf-8")
        if len(text) != row["chars"]:
            raise ValueError("Unicode length mismatch")
        texts[row["sha256"]] = text
    return texts


def gold_score(split, gold, texts):
    starts = {sha: {a for a, _ in original_spans(text, split(text))} for sha, text in texts.items()}
    errors = []
    by_lang, by_feature = defaultdict(Counter), defaultdict(Counter)
    for row in gold:
        left, right = row["score_start"], row["score_end"]
        # Both endpoints were excluded in the approved pilot's blind-sbd.py.
        pred = {i for i in starts[row["sha256"]] if left < i < right}
        truth = set(row["starts"])
        if not all(left < i < right for i in truth):
            raise ValueError("Blind reference out of range")
        counts = dict(matched=len(pred & truth), missed=len(truth-pred), extra=len(pred-truth))
        by_lang[row["lang"]].update(counts)
        for feature in row["features"]:
            by_feature[feature].update(counts)
        errors.append(dict(id=row["id"], missed=sorted(truth-pred), extra=sorted(pred-truth)))
    return dict(by_language=by_lang, by_excerpt_feature=by_feature, errors=errors)


def estimate(rows, chosen, observations):
    # Interpolate time by document length independently for each language and origin.
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["lang"], row["origin"]].append(row["chars"])
    totals = np.zeros(2)
    for (lang, origin), sizes in by_group.items():
        anchors = [r for r in chosen if (r["lang"], r["origin"]) == (lang, origin)]
        for index, q in enumerate((.025, .975)):
            seconds = [np.quantile([o["seconds"] for o in observations if o["sha256"] == r["sha256"]], q)
                       for r in anchors]
            totals[index] += np.interp(sizes, [r["chars"] for r in anchors], seconds).sum()
    return totals.tolist()


def historical_cost(result):
    profile = result / "profiling/summary.csv"
    if not profile.is_file():
        return None
    with profile.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    stage_times = read(result / "execution.json")["stage_seconds"]
    stages = {key: value for key, value in stage_times.items()
              if key.startswith(("transformations_", "measurement."))}
    sat = {name: sum(int(row["active_wall_ns"]) for row in rows if row["name"] == name) / 1e9
           for name in ("transforms.sbd_infer", "transforms.sbd_model_load")}
    if not stages or not all(sat.values()):
        return None
    return {"stages_s": stages, "profile_sha256": filehash(profile), "observed_sat_s": sat,
            "other_measured_stages_s": sum(stages.values()) - sum(sat.values())}


def memory_profile(result, output, root, profile, frozen_panel):
    """Run each requested memory measurement in its own fresh OS process."""
    import resource
    import torch
    frozen = read(frozen_panel)
    if output.exists() or frozen["profiles"][profile] != assets_for(profile):
        raise ValueError("Use a new memory output and the same model assets as the frozen panel")
    rows = frozen["rows"]
    texts = load_texts(rows, result)
    runtime = runtime_identity("cuda")
    if runtime != frozen["runtime"]:
        raise ValueError("Memory check requires the benchmark hardware and package versions")
    gpu_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with segmenter("cuda", root=root, profile=profile) as split:
        for row in rows:
            text = texts[row["sha256"]]
            original_spans(text, split(text))
        torch.cuda.synchronize()
        observed = {"profile": profile, "panel_sha256": filehash(frozen_panel), "documents": len(rows),
                    "runtime": runtime, "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "cuda_before_bytes": gpu_before,
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    save(output, observed)
    return observed


def run(result, output, root, repeats, gold_path=None):
    import resource
    import torch
    if repeats < 3 or output.exists():
        raise ValueError("Use a new output directory and at least three repeats")
    all_rows = inventory(result)
    chosen = panel(all_rows)
    texts = load_texts(chosen, result)
    gold = read(gold_path) if gold_path else None
    references = load_texts(gold["documents"], gold_path.parent) if gold else {}
    runtime = runtime_identity("cuda")
    output.mkdir(parents=True)
    save(output / "panel.json", dict(rows=chosen, runtime=runtime, inventory_sha256=hexdigest(canonical(all_rows)),
                                    gold_sha256=filehash(gold_path) if gold else None,
                                    profiles={p: assets_for(p) for p in PROFILES}))
    cold, observations, scores = {}, {p: [] for p in PROFILES}, {}
    boundaries, confirmed = {}, {}
    with ExitStack() as stack:
        loaded = {}
        for profile in reversed(PROFILES):
            tick = time.perf_counter()
            loaded[profile] = stack.enter_context(segmenter("cuda", root=root, profile=profile))
            cold[profile] = time.perf_counter() - tick
            loaded[profile](texts[chosen[0]["sha256"]])
        for repeat in range(repeats):
            for profile in (PROFILES if repeat % 2 == 0 else reversed(PROFILES)):
                for row in chosen:
                    text = texts[row["sha256"]]
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    tick = time.perf_counter()
                    parts = loaded[profile](text)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - tick
                    spans = original_spans(text, parts)
                    key = (profile, row["sha256"])
                    if boundaries.setdefault(key, spans) != spans:
                        raise ValueError("Non-reproducible boundaries across repeats")
                    observations[profile].append(dict(**row, repeat=repeat, seconds=elapsed,
                        seconds_per_1000_chars=1000*elapsed/len(text),
                        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        cuda_inference_increment_bytes=torch.cuda.max_memory_allocated()-before))
        if gold:
            for profile, split in loaded.items():
                scores[profile] = gold_score(split, gold["excerpts"], references)
        # Separately collect verified sentence ends; split() includes an implicit trailing residual.
        for profile in PROFILES:
            for row in chosen:
                sha = row["sha256"]
                confirmed[profile, sha] = loaded[profile].confirmed_ends(texts[sha])
    summary = {}
    history = historical_cost(result)
    for profile, rows in observations.items():
        projected = estimate(all_rows, chosen, rows)
        summary[profile] = dict(cold_load_including_resource_verification_s=cold[profile],
            document_p50_p95_s=np.percentile([r["seconds"] for r in rows], [50, 95]).tolist(),
            seconds_per_1000_chars=1000*sum(r["seconds"] for r in rows)/sum(r["chars"] for r in rows),
            projected_segmentation_s=projected,
            projected_historical_transform_and_measure_s=[
                value + cold[profile] + history["other_measured_stages_s"] for value in projected] if history else None,
            peak_process_rss_bytes=max(r["process_peak_rss_bytes"] for r in rows),
            peak_cuda_bytes_both_models_resident=max(r["cuda_peak_allocated_bytes"] for r in rows),
            peak_inference_increment_bytes=max(r["cuda_inference_increment_bytes"] for r in rows))
    review = []
    for row in chosen:
        sha = row["sha256"]
        bounds = {p: set(confirmed[p, sha]) for p in PROFILES}
        first_cut = {p: next((end for end in confirmed[p, sha] if end > 5000), None) for p in PROFILES}
        for end in sorted(bounds[PROFILES[0]] ^ bounds[PROFILES[1]], key=lambda e: abs(e-5001))[:2]:
            review.append(dict(**row, end=end, models=[p for p in PROFILES if end in bounds[p]], first_cut=first_cut,
                               excerpt=texts[sha][max(0,end-100):end]+" ⟦⟧ "+texts[sha][end:end+100]))
    save(output / "review.json", review)
    save(output / "observations.json", observations)
    save(output / "summary.json", dict(gpu=runtime["gpu"], panel_size=len(chosen), repeats=repeats,
         projections_parent_documents=len(all_rows), profiles=summary, historical_cost=history, blind=scores))
    return summary


if __name__ == "__main__":
    import json
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--result", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--root", type=Path, default=RUNTIME)
    cli.add_argument("--repeats", type=int, default=5)
    cli.add_argument("--gold", type=Path)
    cli.add_argument("--memory-profile", choices=PROFILES, help="Measure the isolated memory peak of one model")
    cli.add_argument("--panel", type=Path, help="panel.json from the alternating timing run")
    args = cli.parse_args()
    if bool(args.memory_profile) != bool(args.panel):
        cli.error("--memory-profile and --panel must be supplied together")
    result = (memory_profile(args.result, args.output, args.root, args.memory_profile, args.panel)
              if args.memory_profile else run(args.result, args.output, args.root, args.repeats, args.gold))
    print(json.dumps(result, indent=2))
