"""Per-document topology and empirical class distributions for the survey."""
import json
import math
from contextlib import contextmanager, ExitStack
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1]
_PARAMETERS = (
    "tts_width", "tts_stride", "tts_phd_min_points", "tts_workers", "phd_min_points",
    "phd_scales", "phd_repeats", "phd_alpha", "distance_dense_mib", "distance_tile",
)


def default_config():
    """Resolve the shared SciDat settings without importing an encoder or numerical backend."""
    measurements = json.loads((_ROOT / "measurement/defaults.json").read_text("utf-8"))
    distributions = json.loads((_ROOT / "pipeline/analysis-defaults.json").read_text("utf-8"))
    return {"phd_estimator": "scidat_full", "notebook_min_points": 40,
            **{k: measurements[k] for k in _PARAMETERS},
            **{k: distributions[k] for k in ("bins", "pseudocount")}}


def _validate(cfg):
    for key in (*_PARAMETERS, "notebook_min_points", "bins"):
        if key == "phd_alpha":
            continue
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if (cfg["tts_stride"] > cfg["tts_width"] or cfg["tts_phd_min_points"] < 2
            or cfg["tts_width"] - cfg["tts_phd_min_points"] < 7 or cfg["phd_scales"] < 3
            or cfg["phd_min_points"] < 2 or cfg["bins"] < 2 or cfg["notebook_min_points"] < 2):
        raise ValueError("Invalid topology grid or histogram size")
    if cfg["phd_estimator"] not in ("scidat_full", "gritsai_notebook"):
        raise ValueError("Unknown global PHD estimator")
    for key in ("phd_alpha", "pseudocount"):
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")


@contextmanager
def open_topology(cfg, encoder_options=None, *, synthetic=False):
    """Keep RoBERTa and the window CPU pool alive over the entire topology stage."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from .encoders import open_encoder

    _validate(cfg)
    with ExitStack() as stack:
        model = stack.enter_context(open_encoder("token", encoder_options, synthetic=synthetic))
        model.window_pool = None
        if not synthetic and cfg["tts_workers"] > 1:
            model.window_pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=cfg["tts_workers"], mp_context=get_context("spawn")))
        yield model


def _window_rows(points, coordinates, cfg, base_seed, pool):
    from measurement.geometry import seed_for
    from measurement.tts import fit_window

    rows = []
    batch_size = 2 * cfg["tts_workers"]
    for offset in range(0, len(coordinates), batch_size):
        batch = coordinates[offset:offset + batch_size]
        tasks = ((points[a:b], seed_for(base_seed, "window", a, b), cfg, False) for a, b in batch)
        fits = map(fit_window, tasks) if pool is None else pool.map(fit_window, tasks)
        for (start, end), (fit, _) in zip(batch, fits, strict=True):
            rows.append({"start": start, "end": end, **fit})
    return rows


def topology_document(model, text, metrics, cfg, seed):
    """Encode once and calculate only the requested global and/or local estimates."""
    from measurement.geometry import Distances, phd, seed_for, windows
    from measurement.tts import fit_gritsai_cloud

    _validate(cfg)
    requested = set(metrics)
    if not requested or requested - {"kl_tts", "phd_human", "phd_machine"}:
        raise ValueError("Unknown or empty topology selection")
    points, coverage = model.tokens(text)
    n = len(points)
    if n != coverage["n_tokens"] or n != coverage["tokens_covered"]:
        raise ValueError("Topology requires a complete native subword sequence")
    # Distances uses max(mle_k) solely to size a k-nearest candidate list for exact
    # Boruvka search. No MLE is fitted. This value matches the shared distance engine.
    geometry = {**cfg, "mle_k": [20]}
    base_seed = seed_for(seed, coverage["input_sha256"])
    result = {"token_coverage": coverage}
    if requested & {"phd_human", "phd_machine"}:
        distances = Distances(points, geometry, coverage["device"])
        global_seed = seed_for(base_seed, "global")
        if cfg["phd_estimator"] == "scidat_full":
            fit = phd(distances, geometry, global_seed)
        else:
            fit = fit_gritsai_cloud(distances, cfg["notebook_min_points"], global_seed)
        fit["estimator"] = cfg["phd_estimator"]
        result.update(phd=fit["value"], phd_reason=fit["reason"], phd_fit=fit)
        del distances
    if "kl_tts" in requested:
        coordinates = windows(n, cfg["tts_width"], cfg["tts_stride"])
        rows = _window_rows(points, coordinates, geometry, base_seed, getattr(model, "window_pool", None))
        reason = None
        if not rows:
            reason = "too_short_for_tts_window"
        elif any(row["value"] is None for row in rows):
            reason = "invalid_tts_window"
        value = None if reason else math.fsum(row["value"] for row in rows) / len(rows)
        result.update(tts=value, tts_reason=reason, windows=rows)
    return result


def aggregate_topology(rows, cfg):
    """Compare empirical document-level observations within each independent class."""
    import numpy as np
    from pipeline.analysis import bin_edges, divergence

    _validate(cfg)
    groups = {label: {"phd": [], "tts": []} for label in ("human", "machine")}
    for row in rows:
        group = groups[row["label"]]
        for name, values in group.items():
            value = row.get(name)
            if value is not None:
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid document {name}")
                values.append(value)
    result = {"kl_tts": None, "kl_tts_reason": None, "tts_edges": [], "histogram": [],
              "kl_human_machine": None, "kl_machine_human": None}
    for label, obs in groups.items():
        values = obs["phd"]
        result["phd_" + label] = {"n": len(values),
                                  "mean": float(np.mean(values)) if values else None,
                                  "std": float(np.std(values, ddof=0)) if values else None}
    h, m = groups["human"]["tts"], groups["machine"]["tts"]
    result["tts_count"] = {"human": len(h), "machine": len(m)}
    if not h and not m:
        result["kl_tts_reason"] = "no_valid_tts_in_one_or_both_classes"
        return result
    edges = np.unique(bin_edges(h + m, cfg["bins"]))
    if len(edges) == 1:
        edges = np.array([np.nextafter(edges[0], -np.inf), edges[0]])
    counts_h, _ = np.histogram(h, edges)
    counts_m, _ = np.histogram(m, edges)
    alpha = cfg["pseudocount"]
    p = (counts_h + alpha) / (len(h) + len(counts_h) * alpha) if h else None
    q = (counts_m + alpha) / (len(m) + len(counts_m) * alpha) if m else None
    result["tts_edges"] = edges.tolist()
    if h and m:
        forward, reverse = divergence(p, q), divergence(q, p)
        result.update(kl_tts=abs(forward - reverse), kl_human_machine=forward, kl_machine_human=reverse)
    else:
        result["kl_tts_reason"] = "no_valid_tts_in_one_or_both_classes"
    for i, (n_h, n_m) in enumerate(zip(counts_h, counts_m, strict=True)):
        result["histogram"].append({"left": float(edges[i]), "right": float(edges[i + 1]),
                                    "human_count": int(n_h), "machine_count": int(n_m),
                                    "human_probability": float(p[i]) if h else None,
                                    "machine_probability": float(q[i]) if m else None})
    return result
