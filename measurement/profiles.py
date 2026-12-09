"""Comparable scientific method signatures, independent of corpus membership and machine name."""
import json
from pathlib import Path

from pipeline.io import canonical, filehash, hexdigest
from transforms.dictionaries import FILES
from transforms.lexical import GRAMMAR
from transforms.sat import assets_for
from .encoders import ASSETS


ROOT = Path(__file__).resolve().parents[1]
# Each tuple names the encoder and the two operations used for its own statistic.
SHIFT_PROFILES = {
    "main": ("full", "perturbed", "shuffled"),
    "standard_512": ("standard", "perturbed", "shuffled"),
    "prefix_content": ("prefix_content", "perturbed", "shuffled"),
    "operator_full": ("full", "public_perturbed", "all_shuffled"),
    "public_512": ("standard", "public_perturbed", "all_shuffled"),
    "fixed_density": ("full", "fixed_perturbed", None),
}


def metric_profiles(effective_config, synthetic=False):
    def settings(directory, filename):
        baseline = json.loads((ROOT / directory / filename).read_text("utf-8"))
        name = "analysis" if directory == "pipeline" else directory
        return {**baseline, **effective_config.get(name, {})}

    def codes(*names):
        return {name: filehash(ROOT / name) for name in names}

    m = settings("measurement", "defaults.json")
    t = settings("transforms", "defaults.json")
    a = settings("pipeline", "analysis-defaults.json")
    encoder = {key: m[key] for key in ("context_length", "context_margin", "encoder_batch_size")}
    common = {"backend": "synthetic" if synthetic else "live", "encoder": encoder,
              "protocol": "scidat-final-v1"}
    shift = {**common, "asset": ASSETS["text"], "pooling": "mean_owned_content_fp64_l2",
             "seed": t["seed"], "rng": "python_random_MT19937", "transform_profile": t["lexical_profile"]}
    methods = {
        "kl_tts": {**common, "asset": ASSETS["token"], "seed": m["seed"], "seed_policy":m["seed_policy"],
                   "tts_grid": [m[k] for k in ("tts_width", "tts_stride", "tts_phd_min_points")],
                   "estimator": "gritsai_three_slopes_seven_median_exact_mst_alpha1",
                   "bins": a["bins"], "pseudocount": a["pseudocount"],
                   "code": codes("measurement/encoders.py", "measurement/geometry.py", "measurement/tts.py",
                                 "measurement/engine.py", "measurement/statistics.py")},
        "delta_shift": {**shift, "dictionary_hashes": {k:v[2] for k,v in FILES.items()},
                        "grammar": ({"id":"historical_v2_lexeme_sample_before_lookup"} if t["lexical_profile"]=="historical_v2"
                                    else GRAMMAR), "fraction": t["synonym_fraction"],
                        "code": codes("measurement/encoders.py", "measurement/geometry.py", "measurement/statistics.py",
                                      "measurement/engine.py", "transforms/lexical.py", "transforms/dictionaries.py",
                                      "transforms/__init__.py")},
        "kl_shuffle": {**shift, "sat": assets_for(t["sat_model"]), "operator": "selected_reverse_preserve_gaps",
                       "fraction": t["shuffle_fraction"], "epsilon": a["shuffle_epsilon"],
                       "aggregation": "per_language_independent_hash_order_128_median", "alignment_seed": 42,
                       "code": codes("measurement/encoders.py", "measurement/geometry.py", "measurement/engine.py",
                                     "transforms/sat.py", "transforms/__init__.py", "measurement/statistics.py")},
    }
    return {name: {"id": "scidat-final-v1/" + name, "settings": value, "sha256": hexdigest(canonical(value))}
            for name, value in methods.items()}
