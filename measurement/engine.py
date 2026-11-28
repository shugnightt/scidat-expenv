"""Restartable, phase-ordered document measurement entry point."""
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from uuid import uuid4

import numpy as np

from pipeline.profiling import enabled, span

from .encoders import ASSETS, encode, encoder, sha256
from .geometry import Distances, cosine_shift, mle, phd, seed_for, windows
from .tts import fit_window

MODULE = Path(__file__).parent


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode())


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def configuration(config):
    cfg = json.loads((MODULE / "defaults.json").read_text("utf-8"))
    supplied = config.get("measurement", config)
    if "measurement" in config and set(supplied) - set(cfg):
        raise ValueError(f"Unknown measurement settings: {sorted(set(supplied)-set(cfg))}")
    cfg.update({k: v for k, v in supplied.items() if k in cfg})
    for key in ("context_length", "tts_width", "tts_stride", "encoder_batch_size", "phd_scales",
                "phd_repeats", "phd_min_points", "distance_dense_mib", "distance_tile",
                "tts_workers", "tts_phd_min_points"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (type(cfg["seed"]) is not int or type(cfg["context_margin"]) is not int
            or not 0 <= cfg["context_margin"] < (cfg["context_length"] - 2)/2
            or not 0 < cfg["tts_stride"] <= cfg["tts_width"] or cfg["phd_min_points"] < 2
            or cfg["tts_phd_min_points"] < 2 or cfg["tts_width"] - cfg["tts_phd_min_points"] < 7
            or cfg["phd_scales"] < 3
            or not (0 < cfg["phd_alpha"] < float("inf"))):
        raise ValueError("Invalid measurement scales, seed, encoder margins or TTS coverage")
    ks = cfg["mle_k"]
    if not isinstance(ks, list) or not ks or any(type(k) is not int or k < 3 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("mle_k requires distinct integer neighbour counts >= 3")
    if cfg["device"] not in ("auto", "cpu", "cuda") or type(cfg["offline_models"]) is not bool:
        raise ValueError("Invalid device or offline_models")
    return cfg


def identity(cfg, synthetic):
    packages = ["numpy", "scipy"] if synthetic else [
        "numpy", "scipy", "torch", "transformers", "tokenizers", "safetensors", "huggingface-hub",
    ]
    runtime = {"python": sys.version.split()[0], "platform": platform.platform(),
               "packages": {p: importlib.metadata.version(p) for p in packages}}
    if not synthetic:
        import torch
        runtime.update(cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if cfg["device"] != "cpu" and torch.cuda.is_available():
            runtime.update(gpu=torch.cuda.get_device_name(0),
                           capability=list(torch.cuda.get_device_capability(0)))
    return {
        "schema": 2, "protocol": "full-context-global-ph0-mle-gritsai-window-e5-v2",
        "mode": "synthetic" if synthetic else "live", "settings": cfg,
        "models": {} if synthetic else ASSETS, "runtime": runtime,
        "code_sha256": {p.name: sha256(p.read_bytes()) for p in sorted(MODULE.glob("*.py"))
                        if not p.name.startswith("test_")},
    }


def checkpoint(directory, name, dependency_hash, calculate, previous=None):
    path = directory / f"{name}.json"
    with span("measurement.checkpoint.read", checkpoint=name) as labels:
        candidates = [path]
        if previous is not None:
            candidates.append(previous / path.name)
        labels["cache_state"] = "miss"
        for candidate in candidates:
            if not candidate.is_file():
                continue
            labels["cache_state"] = "unverified"
            saved = json.loads(candidate.read_text("utf-8"))
            if saved["payload_sha256"] != digest(saved["value"]):
                labels["cache_state"] = "corrupt"
                raise ValueError(f"Damaged measurement checkpoint: {candidate}")
            if saved["dependency_hash"] == dependency_hash:
                labels["cache_state"] = "hit" if candidate == path else "parent"
                if candidate != path:
                    atomic_json(path, saved)
                return saved["value"]
            labels["cache_state"] = "stale"
    value = calculate()
    with span("measurement.checkpoint.write", checkpoint=name):
        atomic_json(path, {"dependency_hash": dependency_hash, "payload_sha256": digest(value), "value": value})
    return value


def topology(model, text, cfg, directory, hashes, notify, executor, previous):
    """Reuse coverage, global geometry and window batches independently."""
    encoded = None

    def vectors():
        nonlocal encoded
        if encoded is None:
            notify(operation="encode_subwords")
            current = model()
            with span("measurement.topology.encode", device=current.device):
                encoded = encode(current, text, pool=False)
        return encoded

    coverage = checkpoint(directory, "token-coverage", hashes["encoder"], lambda: vectors()[2], previous)
    size = coverage["n_tokens"]
    base_seed = seed_for(cfg["seed"], coverage["input_sha256"])

    def global_fit():
        cloud, _, _ = vectors()
        device = model().device
        notify(operation="prepare_distances", n_tokens=size)
        with span("measurement.distances.prepare", n_tokens=size, device=device):
            data = Distances(cloud, cfg, device)
        with span("measurement.global.phd", n_tokens=size):
            global_phd = phd(data, cfg, seed_for(base_seed, "global"), progress=notify)
        notify(operation="global_mle", n_tokens=size)
        with span("measurement.global.mle", n_tokens=size):
            global_mle = mle(data, cfg)
        return {"phd": global_phd, "mle": global_mle}

    fits = checkpoint(directory, "global", hashes["global"], global_fit, previous)
    coords = windows(size, cfg["tts_width"], cfg["tts_stride"])
    rows = []
    with span("measurement.tts.windows", n_windows=len(coords), width=cfg["tts_width"], stride=cfg["tts_stride"]):
        for batch in range(0, len(coords), 32):
            notify(operation="tts", windows_done=batch, windows_total=len(coords))
            name = f"tts-{batch:07d}"
            batch_coords = coords[batch:batch+32]

            def compute_batch():
                cloud, offsets, _ = vectors()
                profile = enabled()
                tasks = [(cloud[start:end], seed_for(base_seed, "window", start, end), cfg, profile)
                         for start, end in batch_coords]
                pool = executor()
                results = map(fit_window, tasks) if pool is None else pool.map(fit_window, tasks, chunksize=2)
                output = []
                times = []
                for (start, end), (fit, clocks) in zip(batch_coords, results, strict=True):
                    segment = offsets[start:end]
                    output.append({"start": start, "end": end, "char_start": min(s for s, _ in segment),
                                   "char_end": max(e for _, e in segment), "value": fit["value"], "fit": fit})
                    if profile:
                        from pipeline.profiling import worker_span
                        tags = {"window_start": start, "window_end": end}
                        worker_span("measurement.tts.window", clocks["start_ns"], clocks["end_ns"], clocks["pid"], **tags)
                        worker_span("measurement.tts.distances", clocks["start_ns"], clocks["distances_end_ns"], clocks["pid"], **tags)
                        for turn, timing in enumerate(clocks["rounds"]):
                            worker_span("measurement.tts.fit", timing["fit_start_ns"], timing["fit_end_ns"],
                                        clocks["pid"], turn=turn, **tags)
                        times.append({**tags, **clocks})
                if profile:
                    folder = directory.parents[1] / "profiling" / "window-timings" / directory.name
                    atomic_json(folder / f"{name}-{uuid4().hex}.json",
                                {"schema": 1, "unit": "ns", "text_sha256": coverage["input_sha256"],
                                 "window_signature": hashes["windows"], "sizes": output[0]["fit"]["sizes"],
                                 "draw_includes": "sampling_and_exact_mst", "windows": times})
                return output

            detailed = checkpoint(directory, name, hashes["windows"], compute_batch, previous)
            # Keep the large energy arrays in exactly one scientific artifact.
            for index, item in enumerate(detailed):
                fit = item["fit"]
                compact = {k: v for k, v in fit.items() if k != "rounds"}
                compact["rounds"] = [{k: v for k, v in turn.items() if k != "energies"}
                                     for turn in fit["rounds"]]
                compact["details_file"] = f"measurement-checkpoints/{directory.name}/{name}.json"
                compact["details_index"] = index
                rows.append({**item, "fit": compact})
            notify(operation="tts", windows_done=len(rows), windows_total=len(coords))
    with span("measurement.tts.aggregate", n_windows=len(rows)):
        good = [row["value"] for row in rows if row["value"] is not None]
        tts = float(np.mean(good)) if rows and len(good) == len(rows) else None
    reasons = [f"{name}:{fit['reason']}" for name, fit in fits.items() if fit["reason"]]
    if tts is None:
        reasons.append("tts:too_short" if not rows else "tts:invalid_window")
    return {
        "phd": fits["phd"]["value"], "mle": fits["mle"]["value"], "fits": fits,
        "tts": tts, "windows": rows, "reasons": reasons, "token_coverage": coverage,
        "window_coverage": {"unit": "native_subword", "n_tokens": size,
                            "covered": size if rows else 0, "n_windows": len(rows),
                            "n_valid": len(good), "width": cfg["tts_width"], "stride": cfg["tts_stride"]},
    }


def shifts(model, text, transformed, *, resolve=None):
    def embedding(key, value):
        def compute():
            current = model() if resolve is not None else model
            with span("measurement.e5.encode", variant=key, device=current.device):
                vector, _, provenance = encode(current, value, pool=True)
            return {"vector": vector.tolist(), "coverage": provenance}
        cached = compute() if resolve is None else resolve(key, value, compute)
        return np.asarray(cached["vector"], dtype=np.float64), cached["coverage"]

    original, base = embedding("original", text)
    result = {"reasons": [], "e5_coverage": {"original": base}}
    for output, key in (("perturbation", "perturbed"), ("shuffle", "shuffled")):
        with span("measurement.e5.compare", variant=key) as labels:
            changed = transformed[key]
            result[output] = None
            if changed is None or (output == "perturbation" and changed == text):
                labels["input_state"] = "unavailable" if changed is None else "identical"
                result["reasons"].append(f"{output}:no_effective_transformation")
                continue
            if changed == text:
                labels["input_state"] = "reused_original"
                vector, provenance = original, {**base, "identical_to_original": True}
            else:
                labels["input_state"] = "changed"
                vector, provenance = embedding(key, changed)
            result["e5_coverage"][key] = provenance
            with span("measurement.e5.cosine"):
                result[output] = cosine_shift(original, vector)
            if result[output] is None:
                result["reasons"].append(f"{output}:zero_norm")
    return result


def component_signatures(method):
    """An independent dependency key for each scientific stage of a variant run."""
    cfg = method["settings"]
    code = method["code_sha256"]
    encoder_settings = {k: cfg[k] for k in ("context_length", "context_margin", "device", "encoder_batch_size")}
    common = [method["schema"], method["mode"], method["runtime"], code["engine.py"], code["encoders.py"], encoder_settings]
    token = digest([common, method["models"].get("token")])
    global_keys = ("phd_min_points", "phd_scales", "phd_repeats", "phd_alpha", "mle_k",
                   "seed", "distance_dense_mib", "distance_tile")
    window_keys = ("tts_width", "tts_stride", "tts_phd_min_points", "seed", "distance_dense_mib", "distance_tile")
    return {"encoder": token,
            "global": digest([token, code["geometry.py"], {k: cfg[k] for k in global_keys}]),
            "windows": digest([token, code["geometry.py"], code["tts.py"], {k: cfg[k] for k in window_keys}]),
            "shifts": digest([common, method["models"].get("text"), code["geometry.py"]])}


def measure(samples, output_dir: Path, config: dict, *, progress, synthetic=False, previous=None):
    """Compute measurements, optionally reusing verified artifacts in a parent result directory."""
    from transforms import prepare

    cfg = configuration(config)
    output_dir = Path(output_dir)
    base = output_dir / "measurement-checkpoints"
    method = identity(cfg, synthetic)
    signature = digest(method)
    components = component_signatures(method)
    atomic_json(base / "method.json", method)
    keys = [(s["source_id"], s["origin"]) for s in samples]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate source_id and origin in measurement input")
    reuse = {} if previous is None else {"previous": Path(previous)}
    transformed = prepare(samples, output_dir, config, progress=progress, synthetic=synthetic, **reuse)
    records = []
    for sample in samples:
        records.append({"source_id": sample["source_id"], "lang": sample["lang"], "origin": sample["origin"],
                        "text_sha256": sha256(sample["text"].encode()), "measurement_signature": signature,
                        "reasons": []})
    for role, phase in (("token", "topology"), ("text", "shifts")):
        with span("measurement.phase", phase=phase, model_role=role), ExitStack() as stack:
            instance = None
            pool = None

            def model():
                nonlocal instance
                if instance is None:
                    instance = stack.enter_context(encoder(role, cfg, synthetic))
                return instance

            def executor():
                nonlocal pool
                if pool is None and cfg["tts_workers"] > 1:
                    pool = stack.enter_context(ProcessPoolExecutor(cfg["tts_workers"], mp_context=get_context("spawn")))
                return pool

            for i, (sample, row, key) in enumerate(zip(samples, records, keys)):
                directory = base / digest(key)
                parent = None if previous is None else Path(previous) / "measurement-checkpoints" / directory.name
                hashes = {stage: digest([value, key, sample["lang"], row["text_sha256"]])
                          for stage, value in components.items()}
                def notify(**details):
                    progress("measurement.topology", i, len(records), source_id=key[0], origin=key[1], **details)
                progress(f"measurement.{phase}", i, len(records), source_id=key[0], origin=key[1])
                with span("measurement.document", source_id=key[0], origin=key[1], lang=sample["lang"]):
                    if role == "token":
                        result = topology(model, sample["text"], cfg, directory, hashes, notify, executor, parent)
                    else:
                        change = transformed[key]
                        for key_name in ("perturbed", "shuffled"):
                            if change[key_name] is not None and not isinstance(change[key_name], str):
                                raise ValueError("Invalid transform contract")

                        def resolve(name, text, calculate):
                            dependency = digest([hashes["shifts"], name, sha256(text.encode())])
                            return checkpoint(directory, "e5-" + name, dependency, calculate, parent)

                        measured = shifts(model, sample["text"], change, resolve=resolve)
                        combined = digest([hashes["shifts"], [sha256(change[name].encode()) if change[name] is not None
                                                               else None for name in ("perturbed", "shuffled")]])
                        result = checkpoint(directory, "shifts", combined, lambda: measured, parent)
                row["reasons"].extend(result["reasons"])
                row.update({k: v for k, v in result.items() if k != "reasons"})
                progress(f"measurement.{phase}", i + 1, len(records), source_id=key[0], origin=key[1])
    for row in records:
        row["status"] = "invalid" if row["reasons"] else "ok"
        row["reason"] = "; ".join(row["reasons"]) if row["reasons"] else None
    return records
