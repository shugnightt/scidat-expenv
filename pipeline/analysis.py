"""Validate stored observations, align source pairs and derive the machine-readable tables."""
import math
import re
from pathlib import Path

import numpy as np
from scipy.special import rel_entr
from scipy.stats import wasserstein_distance

from measurement.geometry import windows
from .io import read, save, table

METRICS = ("phd", "mle", "tts", "perturbation", "shuffle")
DIVERGENCES = ("kltts", "kl_h_to_g", "kl_g_to_h", "kl_sum", "jsd", "tv", "wasserstein_tts",
               "delta_shift", "klshuffle")
STATS = ("mean", "sd", "median")
HIST_FIELDS = ("scope", "bin", "left", "right", "human_count", "generated_count",
               "human_probability", "generated_probability")
DOC_FIELDS = ("source_id", "lang", "origin", "text_sha256", "status", "reason", "pair_status",
              *METRICS, "n_tokens", "n_windows", "valid_windows", "measurement_signature")
WINDOW_FIELDS = ("source_id", "lang", "origin", "window_index", "start", "end", "char_start",
                 "char_end", "value", "reason", "seed", "slope", "log_energy_rmse")
MEM_FIELDS = ("source_id", "lang", "status", "reason", "source_chars", "generated_chars",
              "human_status", "generated_status")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate(row, cohort):
    if row["status"] not in ("ok", "invalid") or row["lang"] != cohort["lang"]:
        raise ValueError(f"Inconsistent measurement status or language for {row['source_id']}")
    if not re.fullmatch(r"[a-f0-9]{64}", row["text_sha256"]):
        raise ValueError("Measurement is missing its UTF-8 text digest")
    member_hash = cohort.get("source_sha256" if row["origin"] == "human" else "article_sha256")
    if member_hash is not None and member_hash != row["text_sha256"]:
        raise ValueError("Document hash disagrees with the paired corpus")
    cov = row["window_coverage"]
    tok = row["token_coverage"]
    if tok["input_sha256"] != row["text_sha256"] or row["e5_coverage"]["original"]["input_sha256"] != row["text_sha256"]:
        raise ValueError("Encoder input disagrees with the measured text")
    for entry in row["e5_coverage"].values():
        if entry["n_tokens"] != entry["tokens_covered"]:
            raise ValueError("Incomplete E5 document coverage")
    n = cov["n_tokens"]
    if not (type(n) is int and n >= 0 and tok["tokens_covered"] == n == tok["n_tokens"]):
        raise ValueError("Incomplete native token coverage")
    cursor = 0
    for a, b, s, e in tok["blocks"]:
        if not (0 <= a <= s == cursor < e <= b <= n):
            raise ValueError("Invalid ownership of encoder token positions")
        cursor = e
    if cursor != n:
        raise ValueError("Missing encoder positions")
    expected = windows(n, cov["width"], cov["stride"])
    rows = row["windows"]
    if (len(rows) != cov["n_windows"] or [(w["start"], w["end"]) for w in rows] != expected
            or cov["covered"] != (n if expected else 0)):
        raise ValueError("TTS grid disagrees with saved coverage")
    values = []
    char_limit = cohort["source_chars"] if row["origin"] == "human" else cohort["generated_chars"]
    for w in rows:
        if not (0 <= w["char_start"] <= w["char_end"] <= char_limit):
            raise ValueError("Window is outside the original Unicode text")
        if w["value"] is not None:
            if not finite(w["value"]) or w["value"] <= 0:
                raise ValueError("Invalid numeric PH estimate")
            values.append(w["value"])
    if len(values) != cov["n_valid"]:
        raise ValueError("Window count disagrees with valid values")
    mean = math.fsum(values)/len(values) if values and len(values) == len(rows) else None
    if ((mean is None) != (row["tts"] is None)
            or (mean is not None and not math.isclose(mean, row["tts"], rel_tol=1e-12))):
        raise ValueError("Document TTS disagrees with the mean of its windows")
    for name in METRICS:
        value = row[name]
        if value is None:
            if row["status"] == "ok":
                raise ValueError(f"Missing {name} for a valid document")
        elif not finite(value) or (name in ("perturbation", "shuffle") and not 0 <= value <= 2) or (
                name in ("tts", "phd", "mle") and value <= 0):
            raise ValueError(f"Invalid {name} measurement")
    if (row["status"] == "invalid") != bool(row["reason"]):
        raise ValueError("Measurement exclusion reason disagrees with status")


def divergence(p, q):
    return max(0., float(np.sum(rel_entr(p, q))))


def summarize(scope, memberships, pairs, cfg):
    group = [m for m in memberships if scope == "ALL" or m["lang"].upper() == scope]
    ids = [m["source_id"] for m in group if m["status"] == "ok"]
    n = len(ids)
    record = {"scope": scope, "n_sources": len(group), "n_pairs": n, "n_excluded": len(group)-n,
              "n_pairs_ru": sum(m["status"] == "ok" and m["lang"].upper()=="RU" for m in group),
              "n_pairs_en": sum(m["status"] == "ok" and m["lang"].upper()=="EN" for m in group),
              "reason": None, "delta_shift_reason": None, "klshuffle_reason": None,
              "bins": cfg["bins"], "pseudocount": cfg["pseudocount"], "shuffle_epsilon": cfg["shuffle_epsilon"]}
    record.update(dict.fromkeys(DIVERGENCES))
    by = {origin: {m: np.array([pairs[sid, origin][m] for sid in ids], dtype=float) for m in METRICS}
          for origin in ("human", "generated")}
    for origin, values in by.items():
        for metric, v in values.items():
            stats = (float(v.mean()),float(v.std(ddof=0)),float(np.median(v))) if n else (None,)*3
            for key, val in zip(STATS, stats):
                record[f"{metric}_{origin}_{key}"] = val
    histogram = []
    if n == 0:
        record["reason"] = "no_eligible_pairs"
        return record, histogram
    h, g = by["human"]["tts"], by["generated"]["tts"]
    lo, hi = min(h.min(), g.min()), max(h.max(), g.max())
    edges = np.linspace(lo, hi if hi > lo else lo+1., cfg["bins"] + 1)
    hc, gc = np.histogram(h, edges)[0], np.histogram(g, edges)[0]
    alpha = cfg["pseudocount"]
    p = (hc+alpha)/(n+len(hc)*alpha)
    q = (gc+alpha)/(n+len(gc)*alpha)
    for i in range(len(hc)):
        histogram.append(dict(scope=scope, bin=i, left=float(edges[i]), right=float(edges[i+1]),
                              human_count=int(hc[i]), generated_count=int(gc[i]),
                              human_probability=float(p[i]), generated_probability=float(q[i])))
    if n < 2:
        record["reason"] = "fewer_than_two_pairs"
        return record, histogram
    forward, reverse = divergence(p, q), divergence(q, p)
    middle = (p + q)/2
    record.update(kl_h_to_g=forward, kl_g_to_h=reverse, kltts=abs(forward-reverse),
                  kl_sum=forward+reverse, jsd=(divergence(p,middle)+divergence(q,middle))/2,
                  tv=float(np.sum(np.abs(p-q))/2), wasserstein_tts=float(wasserstein_distance(h,g)))
    hm, gm = record["perturbation_human_mean"], record["perturbation_generated_mean"]
    if min(hm,gm) > 0:
        record["delta_shift"] = math.log(hm) - math.log(gm)
    else:
        record["delta_shift_reason"] = "nonpositive_mean_perturbation"
    x, y = by["human"]["shuffle"], by["generated"]["shuffle"]
    if min(x.sum(), y.sum()) > 0:
        x, y = x + cfg["shuffle_epsilon"], y + cfg["shuffle_epsilon"]
        record["klshuffle"] = divergence(x/x.sum(), y/y.sum())
    else:
        record["klshuffle_reason"] = "zero_observed_shuffle_mass"
    return record, histogram


def analyze(result_dir: Path, config: dict):
    result_dir = Path(result_dir)
    cfg = config["analysis"]
    if (type(cfg["bins"]) is not int or cfg["bins"] < 2
            or any(not finite(cfg[k]) or cfg[k] <= 0 for k in ("pseudocount", "shuffle_epsilon"))):
        raise ValueError("Invalid histogram or shuffle smoothing settings")
    observations = read(result_dir / "measurements.json")
    cohort = read(result_dir / "cohort.json")
    sources, pairs = {}, {}
    for item in cohort:
        sid = item["source_id"]
        if sid in sources or item["lang"].lower() not in ("ru","en") or item["status"] not in ("ok","excluded"):
            raise ValueError(f"Invalid or duplicate cohort entry {sid}")
        if item["status"] == "excluded" and not item["reason"]:
            raise ValueError(f"Missing cohort exclusion reason for {sid}")
        sources[sid] = item
    for row in observations:
        sid, origin = row["source_id"], row["origin"]
        if sid not in sources or origin not in ("human","generated") or (sid,origin) in pairs:
            raise ValueError(f"Unmapped or duplicate measurement {sid}/{origin}")
        validate(row, sources[sid])
        pairs[sid,origin] = row
    signatures = {row["measurement_signature"] for row in observations}
    if len(signatures) > 1:
        raise ValueError("Incompatible measurement methods in one iteration")
    memberships = []
    docs, series = [], []
    for sid in sorted(sources, key=str):
        item = dict(sources[sid])
        reasons = [item["reason"]] if item["status"] == "excluded" else []
        for origin in ("human","generated"):
            row = pairs.get((sid,origin))
            item[f"{origin}_status"] = row["status"] if row else "unmeasured"
            if row is None and item["status"] == "ok":
                raise ValueError(f"Missing measurement for eligible input {sid}/{origin}")
            if row and row["status"] == "invalid":
                reasons.append(f"{origin}={row['reason']}")
        item.update(status="excluded" if reasons else "ok", reason=" | ".join(reasons) or None)
        memberships.append(item)
        for origin in ("human","generated"):
            row = pairs.get((sid,origin))
            if row is None:
                continue
            cov = row["window_coverage"]
            docs.append({**{key: row[key] for key in DOC_FIELDS if key in row}, "pair_status": item["status"],
                         "n_tokens": cov["n_tokens"], "n_windows": cov["n_windows"], "valid_windows": cov["n_valid"]})
            for i, w in enumerate(row["windows"]):
                fit = w["fit"]
                series.append(dict(source_id=sid, lang=row["lang"], origin=origin, window_index=i,
                                   **{k:w[k] for k in ("start","end","char_start","char_end","value")},
                                   **{k:fit.get(k) for k in ("reason","seed","slope","log_energy_rmse")}))
    summary, histogram = [], []
    for scope in ("ALL","RU","EN"):
        record, hist = summarize(scope, memberships, pairs, cfg)
        summary.append(record)
        histogram.extend(hist)
    out = result_dir / "tables"
    save(out / "summary.json", summary)
    table(out / "summary.csv", summary[0].keys(), summary)
    table(out / "histogram.csv", HIST_FIELDS, histogram)
    table(out / "documents.csv", DOC_FIELDS, docs)
    table(out / "windows.csv", WINDOW_FIELDS, series)
    table(out / "memberships.csv", MEM_FIELDS, memberships)
    return summary
