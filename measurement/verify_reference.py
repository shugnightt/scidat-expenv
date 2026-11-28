"""Read-only regression against the frozen pilot20-v1-001 PHD acceptance set."""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pipeline.io import filehash, read
from .encoders import encode, encoder
from .engine import configuration
from .geometry import seed_for, windows
from .tts import fit_window


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(observed, expected, where):
    require(math.isclose(observed, expected, rel_tol=0, abs_tol=1e-10),
            f"{where}: expected {expected}, observed {observed}")


def verify(result_dir, review_dir, live=False):
    full = review_dir / "phd-notebook-full-v1"
    conditions = read(full / "conditions.json")
    expected = read(full / "summary.json")
    reference_rows = review_dir / "phd-notebook-v1/values.csv"
    require(filehash(reference_rows) == conditions["known_answer_sha256"], "Control CSV checksum")
    require(filehash(result_dir / "measurements.json") == conditions["source_measurements_sha256"],
            "Baseline measurements checksum")
    with reference_rows.open(encoding="utf-8", newline="") as stream:
        anchors = {(r["source_id"], r["origin"], int(r["start_token"]), int(r["end_token"])): float(r["value"])
                   for r in csv.DictReader(stream) if r["estimator"] == "gritsai_notebook_kernel"
                   and int(r["seed"]) == 42 and int(r["n"]) == 100}
    with (full / "document-tts.csv").open(encoding="utf-8", newline="") as stream:
        documents = list(csv.DictReader(stream))
    cohort = {r["source_id"]: r for r in read(result_dir / "cohort.json")}
    baseline = {(r["source_id"], r["origin"]): r for r in read(result_dir / "measurements.json")}
    cfg = configuration({"device": "cuda", "offline_models": True})
    seen = set()
    matched = set()
    total = 0
    with ExitStack() as stack:
        model = pool = None
        if live:
            model = stack.enter_context(encoder("token", cfg, False))
            pool = stack.enter_context(ProcessPoolExecutor(cfg["tts_workers"], mp_context=get_context("spawn")))
        for doc in documents:
            sid, side = doc["source_id"], doc["origin"]
            key = (sid, side)
            label = f"{sid}/{side}"
            require(key in baseline and key not in seen, f"Document identity {label}")
            seen.add(key)
            saved = read(full / f"{sid}.{side}.json")
            require(saved["conditions_sha256"] == filehash(full / "conditions.json"), f"Conditions {label}")
            path_key = "source_path" if side == "human" else "article_path"
            path = (result_dir / cohort[sid][path_key]).resolve()
            require(path.is_relative_to(result_dir.resolve()) and filehash(path) == doc["text_sha256"],
                    f"Document hash {label}")
            coverage = saved["coverage"]
            require(coverage == baseline[key]["token_coverage"], f"Token coverage {label}")
            n = int(doc["n_tokens"])
            require(n == coverage["n_tokens"] == coverage["tokens_covered"], f"Coverage size {label}")
            coords = windows(n, cfg["tts_width"], cfg["tts_stride"])
            rows = saved["windows"]
            require(coords == [(r["start"], r["end"]) for r in rows], f"Window grid {label}")
            base_seed = seed_for(cfg["seed"], doc["text_sha256"])
            values = []
            for row in rows:
                a, b = row["start"], row["end"]
                seed = seed_for(base_seed, "window", a, b)
                require(row["seed"] == seed and row["round_seeds"] ==
                        [seed_for(seed, "independent_round", i) for i in range(3)], f"Seed {label}:{a}")
                value = 1 / (1 - float(np.mean(row["slopes"])))
                close(value, row["value"], f"Stored slopes {label}:{a}")
                values.append(value)
                anchor = (*key, a, b)
                if anchor in anchors:
                    close(value, anchors[anchor], f"Independent control {anchor}")
                    matched.add(anchor)
            if live:
                cloud, offsets, actual = encode(model, path.read_bytes().decode("utf-8"), pool=False)
                require(actual == coverage, f"New encoder coverage {label}")
                for batch in range(0, len(rows), 32):
                    group = rows[batch:batch + 32]
                    tasks = [(cloud[r["start"]:r["end"]], r["seed"], cfg, False) for r in group]
                    for r, (fit, _) in zip(group, pool.map(fit_window, tasks, chunksize=2), strict=True):
                        segment = offsets[r["start"]:r["end"]]
                        require((r["char_start"], r["char_end"]) ==
                                (min(a for a, _ in segment), max(b for _, b in segment)), f"Offsets {label}")
                        require(fit["value"] is not None, f"Invalid new fit {label}:{r['start']}")
                        close(fit["value"], r["value"], f"New window {label}:{r['start']}")
            close(float(np.mean(values)), float(doc["tts"]), f"Article TTS {label}")
            total += len(rows)
    require(seen == set(baseline) and len(seen) == 38, "Expected both sides of 19 frozen pairs")
    require(matched == set(anchors) and len(matched) == expected["known_answers"] == 36, "Incomplete anchors")
    require(total == expected["total_windows"] == 10613, "Incomplete pilot window set")
    return {"mode": "fresh_cuda_embeddings" if live else "archived_measurements",
            "documents": len(seen), "windows": total, "control_windows": len(matched)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result_dir", type=Path, help="Imported pilot20-v1-001/result directory")
    cli.add_argument("review_dir", type=Path, help="Extracted PHD review directory")
    cli.add_argument("--live", action="store_true", help="Recompute every window with offline CUDA RoBERTa weights")
    args = cli.parse_args()
    print(json.dumps(verify(args.result_dir, args.review_dir, args.live)))
