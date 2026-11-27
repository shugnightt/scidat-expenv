"""Restartable, phase-ordered document measurement entry point."""
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np

from .encoders import ASSETS, encode, encoder, sha256
from .geometry import Distances, cosine_shift, mle, phd, seed_for, windows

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
                "phd_repeats", "phd_min_points", "distance_dense_mib", "distance_tile"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (type(cfg["seed"]) is not int or type(cfg["context_margin"]) is not int
            or not 0 <= cfg["context_margin"] < (cfg["context_length"] - 2)/2
            or not 0 < cfg["tts_stride"] <= cfg["tts_width"] or cfg["phd_min_points"] < 2
            or cfg["tts_width"] < cfg["phd_min_points"] + 2 or cfg["phd_scales"] < 3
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
        "schema": 1, "protocol": "full-context-owned-subwords-ph0-mle-e5-1",
        "mode": "synthetic" if synthetic else "live", "settings": cfg,
        "models": {} if synthetic else ASSETS, "runtime": runtime,
        "code_sha256": {p.name: sha256(p.read_bytes()) for p in sorted(MODULE.glob("*.py"))
                        if not p.name.startswith("test_")},
    }


def checkpoint(directory, name, dependency_hash, calculate):
    path = directory / f"{name}.json"
    if path.is_file():
        saved = json.loads(path.read_text("utf-8"))
        if saved["payload_sha256"] != digest(saved["value"]):
            raise ValueError(f"Damaged measurement checkpoint: {path}")
        if saved["dependency_hash"] == dependency_hash:
            return saved["value"]
    value = calculate()
    atomic_json(path, {"dependency_hash": dependency_hash, "payload_sha256": digest(value), "value": value})
    return value


def topology(model, text, cfg, directory, fingerprint, notify):
    notify(operation="encode_subwords")
    cloud, offsets, coverage = encode(model, text, pool=False)
    size = len(cloud)
    notify(operation="prepare_distances", n_tokens=size)
    data = Distances(cloud, cfg, model.device)
    base_seed = seed_for(cfg["seed"], coverage["input_sha256"])
    def global_fit():
        global_phd = phd(data, cfg, seed_for(base_seed, "global"), progress=notify)
        notify(operation="global_mle", n_tokens=size)
        return {"phd": global_phd, "mle": mle(data, cfg)}
    fits = checkpoint(directory, "global", fingerprint, global_fit)
    coords = windows(size, cfg["tts_width"], cfg["tts_stride"])
    rows = []
    for batch in range(0, len(coords), 32):
        notify(operation="tts", windows_done=batch, windows_total=len(coords))
        def compute_batch():
            output = []
            for start, end in coords[batch:batch+32]:
                dense = None if data.dense is None else data.dense[start:end, start:end]
                local = Distances(cloud[start:end], cfg, model.device, dense=dense)
                fit = phd(local, cfg, seed_for(base_seed, "window", start, end))
                segment = offsets[start:end]
                output.append({"start": start, "end": end, "char_start": min(s for s, _ in segment),
                               "char_end": max(e for _, e in segment), "value": fit["value"], "fit": fit})
            return output
        rows.extend(checkpoint(directory, f"tts-{batch:07d}", fingerprint, compute_batch))
        notify(operation="tts", windows_done=len(rows), windows_total=len(coords))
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


def shifts(model, text, transformed):
    original, _, base = encode(model, text, pool=True)
    result = {"reasons": [], "e5_coverage": {"original": base}}
    for output, key in (("perturbation", "perturbed"), ("shuffle", "shuffled")):
        changed = transformed[key]
        result[output] = None
        if changed is None or (output == "perturbation" and changed == text):
            result["reasons"].append(f"{output}:no_effective_transformation")
            continue
        if changed == text:
            vector, provenance = original, {**base, "identical_to_original": True}
        else:
            vector, _, provenance = encode(model, changed, pool=True)
        result["e5_coverage"][key] = provenance
        result[output] = cosine_shift(original, vector)
        if result[output] is None:
            result["reasons"].append(f"{output}:zero_norm")
    return result


def measure(samples, output_dir: Path, config: dict, *, progress, synthetic=False):
    """Return one row per input, preserving its identity and input order."""
    from transforms import prepare

    cfg = configuration(config)
    output_dir = Path(output_dir)
    base = output_dir / "measurement-checkpoints"
    method = identity(cfg, synthetic)
    signature = digest(method)
    atomic_json(base / "method.json", method)
    keys = [(s["source_id"], s["origin"]) for s in samples]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate source_id and origin in measurement input")
    transformed = prepare(samples, output_dir, config, progress=progress, synthetic=synthetic)
    records, directories = [], []
    for key, sample in zip(keys, samples):
        change = transformed[key]
        if any(change[k] is not None and not isinstance(change[k], str) for k in ("perturbed", "shuffled")):
            raise ValueError("Invalid transform contract")
        row = {"source_id": sample["source_id"], "lang": sample["lang"], "origin": sample["origin"],
               "text_sha256": sha256(sample["text"].encode()), "measurement_signature": signature}
        directories.append(base / digest(key))
        records.append(row)
    for role, phase in (("token", "topology"), ("text", "shifts")):
        # Acquire the large model lazily. A fully checkpointed phase requires no weights.
        from contextlib import ExitStack
        with ExitStack() as stack:
            model = None
            for i, (sample, row, key, directory) in enumerate(zip(samples, records, keys, directories)):
                change = transformed[key]
                fingerprint = digest([signature, key, sample["lang"], row["text_sha256"],
                                      [sha256(change[k].encode()) if change[k] is not None else None
                                       for k in ("perturbed", "shuffled")] if role == "text" else None])
                def calculate():
                    nonlocal model
                    if model is None:
                        model = stack.enter_context(encoder(role, cfg, synthetic))
                    if role == "text":
                        return shifts(model, sample["text"], change)
                    def notify(**details):
                        progress("measurement.topology", i, len(records), source_id=key[0],
                                 origin=key[1], **details)
                    return topology(model, sample["text"], cfg, directory, fingerprint, notify)
                progress(f"measurement.{phase}", i, len(records), source_id=key[0], origin=key[1])
                result = checkpoint(directory, phase, fingerprint, calculate)
                row.setdefault("reasons", []).extend(result["reasons"])
                row.update({k:v for k,v in result.items() if k != "reasons"})
                progress(f"measurement.{phase}", i+1, len(records), source_id=key[0], origin=key[1])
    for row in records:
        row["status"] = "invalid" if row["reasons"] else "ok"
        row["reason"] = "; ".join(row["reasons"]) if row["reasons"] else None
    return records
