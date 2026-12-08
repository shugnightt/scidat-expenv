"""Window-local estimator from the Gritsai notebook, on complete RoBERTa windows."""
import os
from time import perf_counter_ns

import numpy as np
from scipy.spatial.distance import pdist, squareform

from .geometry import Distances, seed_for


def fit_window(task):
    """The result is deterministic. Worker timings travel separately to the profiler."""
    points, seed, cfg, profiled = task
    clock = perf_counter_ns if profiled else lambda: 0
    started = clock()
    matrix = squareform(pdist(points, metric="euclidean"))
    distances = Distances(points, cfg, "cpu", dense=matrix)
    times = {"pid": os.getpid(), "start_ns": started, "distances_end_ns": clock(), "rounds": []}
    fit = fit_gritsai_cloud(distances, cfg["tts_phd_min_points"], seed, times if profiled else None)
    times["end_ns"] = clock()
    return fit, times


def fit_gritsai_cloud(distances, minimum, seed, timings=None):
    """Fit the notebook scaling estimator on an exact dense or tiled distance backend."""
    n = len(distances.points)
    step = (n - minimum) // 7
    sizes = list(range(minimum, n, step)) if step > 0 else []
    fit = {"estimator": "gritsai_window_v1", "n_points": n, "alpha": 1.0,
           "sizes": sizes, "seed": seed, "rounds": [], "slope": None,
           "log_energy_rmse": None, "value": None, "reason": None}
    if not sizes:
        fit["reason"] = "insufficient_distinct_phd_scales"
        return fit
    profiled = timings is not None
    clock = perf_counter_ns if profiled else lambda: 0
    x = np.log(sizes)
    for turn in range(3):
        round_seed = seed_for(seed, "independent_round", turn)
        rng = np.random.default_rng(round_seed)
        energies = []
        elapsed = []
        for size in sizes:
            draws = []
            durations = []
            for _ in range(7):
                begin = clock()
                indices = np.sort(rng.choice(n, size, replace=False))
                draws.append(distances.mst_energy(indices, 1.0))
                if profiled:
                    durations.append(clock() - begin)
            energies.append(draws)
            if profiled:
                elapsed.append(durations)
        begin_fit = clock()
        medians = np.median(energies, axis=1)
        row = {"seed": round_seed, "energies": energies, "slope": None, "log_energy_rmse": None}
        fit["rounds"].append(row)
        if not np.all(np.isfinite(medians) & (medians > 0)):
            fit["reason"] = "nonpositive_phd_energy"
        else:
            y = np.log(medians)
            slope, intercept = np.polyfit(x, y, 1)
            row.update(slope=float(slope), log_energy_rmse=float(np.sqrt(np.mean((y - (slope*x + intercept))**2))))
        if profiled:
            timings["rounds"].append({"draw_ns": elapsed, "fit_start_ns": begin_fit, "fit_end_ns": clock()})
        if fit["reason"]:
            break
    if not fit["reason"]:
        fit["slope"] = float(np.mean([r["slope"] for r in fit["rounds"]]))
        fit["log_energy_rmse"] = float(np.mean([r["log_energy_rmse"] for r in fit["rounds"]]))
        if fit["slope"] >= 1 or not np.isfinite(fit["slope"]):
            fit["reason"] = "phd_slope_outside_domain"
        else:
            fit["value"] = 1 / (1 - fit["slope"])
    return fit
