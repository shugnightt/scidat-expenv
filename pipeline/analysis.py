"""Validate stored observations, align source pairs and derive the machine-readable tables."""
import math
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import rel_entr
from scipy.stats import wasserstein_distance

from measurement.geometry import windows
from .profiling import span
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
              "human_status", "generated_status", "quintile", "strata_source", "rank_sha256",
              "source_sha256", "article_sha256", "length_ratio")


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


def validate_settings(cfg):
    if (type(cfg["bins"]) is not int or cfg["bins"] < 2
            or any(not finite(cfg[k]) or cfg[k] <= 0 for k in ("pseudocount", "shuffle_epsilon"))):
        raise ValueError("Invalid histogram or shuffle smoothing settings")


def length_strata(cohort, manifest):
    """Use the original, pre-generation strata, including ineligible documents."""
    strata = {}

    def assign(sid, quintile, lang):
        if (sid not in cohort or cohort[sid]["lang"] != lang or type(quintile) is not int
                or not 1 <= quintile <= 5 or sid in strata):
            raise ValueError(f"Invalid or duplicate input stratum for {sid}")
        strata[sid] = quintile

    for group in manifest.get("selection", {}).get("strata", []):
        for sid in group["selected"]:
            assign(sid, group["quintile"], group["lang"])
    for doc in manifest.get("documents", []):
        if "quintile" in doc:
            sid = doc["source_id"]
            if sid in strata and doc["quintile"] == strata[sid] and doc["lang"] == cohort[sid]["lang"]:
                continue
            assign(sid, doc["quintile"], doc["lang"])
    if strata:
        if set(strata) != set(cohort):
            raise ValueError("Incomplete length strata in input manifest")
        return strata, "input_manifest"

    # Older packages do not store quintiles. Rank all normalized sources before
    # eligibility filtering. The source ID resolves equal lengths reproducibly.
    for lang in ("ru", "en"):
        ids = sorted((sid for sid, r in cohort.items() if r["lang"] == lang),
                     key=lambda sid: (cohort[sid]["source_chars"], sid))
        for i, sid in enumerate(ids):
            strata[sid] = 1 + (5 * i // len(ids))
    return strata, "source_length_rank_v1"


def balance(memberships):
    """Mark excess eligible pairs using only language, input length and ID."""
    by_lang = {lang: [m for m in memberships if m["status"] == "ok" and m["lang"] == lang]
               for lang in ("ru", "en")}
    larger, smaller = sorted(by_lang.values(), key=len, reverse=True)
    target = len(smaller)
    if len(larger) == target:
        return
    reference = Counter(m["quintile"] for m in smaller)
    by_quintile = {}
    for m in larger:
        by_quintile.setdefault(m["quintile"], []).append(m)
    for group in by_quintile.values():
        group.sort(key=lambda m: (m["rank_sha256"], m["source_id"]))

    def removal_priority(q):
        last = by_quintile[q][-1]
        return len(by_quintile[q]) - reference[q], last["rank_sha256"], last["source_id"]

    for _ in range(len(larger) - target):
        q = max(by_quintile, key=removal_priority)
        member = by_quintile[q].pop()
        member.update(status="excluded", reason="language_balance" if target else "no_eligible_other_language")
        if not by_quintile[q]:
            del by_quintile[q]


def bin_edges(values, count):
    lo, hi = float(min(values)), float(max(values))
    return np.linspace(lo, hi if hi > lo else lo + 1., count + 1)


def summarize(scope, memberships, pairs, cfg, *, edges=None):
    with span('analysis.eligible', scope=scope):
        group = [m for m in memberships if scope == "ALL" or m["lang"].upper() == scope]
        ids = [m["source_id"] for m in group if m["status"] == "ok"]
        n = len(ids)
        record = {"scope": scope, "n_sources": len(group), "n_pairs": n, "n_excluded": len(group)-n,
                  "n_pairs_ru": sum(m["status"] == "ok" and m["lang"].upper()=="RU" for m in group),
                  "n_pairs_en": sum(m["status"] == "ok" and m["lang"].upper()=="EN" for m in group),
                  "reason": None, "delta_shift_reason": None, "klshuffle_reason": None,
                  "bins": cfg["bins"], "pseudocount": cfg["pseudocount"], "shuffle_epsilon": cfg["shuffle_epsilon"]}
        record.update(dict.fromkeys(DIVERGENCES))
        available_lengths = [m["length_ratio"] for m in group if m.get("length_ratio") is not None]
        record["n_length_ratios"] = len(available_lengths)
        record["median_length_ratio"] = float(np.median(available_lengths)) if available_lengths else None
        record["within_20pct_length"] = sum(0.8 <= r <= 1.2 for r in available_lengths)
        for origin in ("human", "generated"):
            record[f"empty_bins_{origin}"] = None
            record[f"zero_shuffle_{origin}"] = sum(pairs[sid, origin]["shuffle"] == 0 for sid in ids)
            record[f"zero_perturbation_{origin}"] = sum(pairs[sid, origin]["perturbation"] == 0 for sid in ids)
    with span('analysis.arrays', scope=scope, n_pairs=n):
        by = {origin: {m: np.array([pairs[sid, origin][m] for sid in ids], dtype=float) for m in METRICS}
              for origin in ("human", "generated")}
    for origin, values in by.items():
        for metric, v in values.items():
            for key in STATS:
                if n:
                    with span(f"analysis.stats.{key}", scope=scope, origin=origin, metric=metric):
                        if key == "mean":
                            val = float(v.mean())
                        elif key == "sd":
                            val = float(v.std(ddof=0))
                        else:
                            val = float(np.median(v))
                else:
                    val = None
                record[f"{metric}_{origin}_{key}"] = val
    histogram = []
    if n == 0:
        record["reason"] = "no_eligible_pairs"
        return record, histogram
    with span('analysis.histogram.edges', scope=scope, metric="tts"):
        h, g = by["human"]["tts"], by["generated"]["tts"]
        if edges is None:
            edges = bin_edges(np.concatenate((h, g)), cfg["bins"])
        elif (len(edges) != cfg["bins"] + 1 or not np.all(np.isfinite(edges))
              or not np.all(np.diff(edges) > 0) or edges[0] > min(h.min(), g.min())
              or edges[-1] < max(h.max(), g.max())):
            raise ValueError("Shared histogram edges do not cover the compared observations")
    with span("analysis.histogram.count", scope=scope, origin="human", metric="tts"):
        hc = np.histogram(h, edges)[0]
    with span("analysis.histogram.count", scope=scope, origin="generated", metric="tts"):
        gc = np.histogram(g, edges)[0]
    record["empty_bins_human"] = int(np.count_nonzero(hc == 0))
    record["empty_bins_generated"] = int(np.count_nonzero(gc == 0))
    with span('analysis.histogram.smoothing', scope=scope, metric="tts"):
        alpha = cfg["pseudocount"]
        p = (hc+alpha)/(n+len(hc)*alpha)
        q = (gc+alpha)/(n+len(gc)*alpha)
    with span('analysis.histogram.rows', scope=scope, metric="tts"):
        for i in range(len(hc)):
            histogram.append(dict(scope=scope, bin=i, left=float(edges[i]), right=float(edges[i+1]),
                                  human_count=int(hc[i]), generated_count=int(gc[i]),
                                  human_probability=float(p[i]), generated_probability=float(q[i])))
    if n < 2:
        record["reason"] = "fewer_than_two_pairs"
        return record, histogram
    with span("analysis.kl", scope=scope, metric="kl_h_to_g", direction="human_to_generated"):
        forward = record["kl_h_to_g"] = divergence(p, q)
    with span("analysis.kl", scope=scope, metric="kl_g_to_h", direction="generated_to_human"):
        reverse = record["kl_g_to_h"] = divergence(q, p)
    with span("analysis.kltts", scope=scope, metric="kltts"):
        record["kltts"] = abs(forward-reverse)
    with span("analysis.kl_sum", scope=scope, metric="kl_sum"):
        record["kl_sum"] = forward+reverse
    with span("analysis.jsd", scope=scope, metric="jsd"):
        middle = (p + q)/2
        with span("analysis.jsd.component", scope=scope, metric="jsd", direction="human_to_mixture"):
            left = divergence(p, middle)
        with span("analysis.jsd.component", scope=scope, metric="jsd", direction="generated_to_mixture"):
            right = divergence(q, middle)
        record["jsd"] = (left+right)/2
    with span("analysis.tv", scope=scope, metric="tv"):
        record["tv"] = float(np.sum(np.abs(p-q))/2)
    with span("analysis.wasserstein", scope=scope, metric="wasserstein_tts"):
        record["wasserstein_tts"] = float(wasserstein_distance(h,g))
    with span('analysis.delta_shift', scope=scope, metric="delta_shift"):
        hm, gm = record["perturbation_human_mean"], record["perturbation_generated_mean"]
        if min(hm,gm) > 0:
            record["delta_shift"] = math.log(hm) - math.log(gm)
        else:
            record["delta_shift_reason"] = "nonpositive_mean_perturbation"
    with span('analysis.klshuffle', scope=scope, metric="klshuffle", direction="human_to_generated"):
        x, y = by["human"]["shuffle"], by["generated"]["shuffle"]
        if min(x.sum(), y.sum()) > 0:
            x, y = x + cfg["shuffle_epsilon"], y + cfg["shuffle_epsilon"]
            record["klshuffle"] = divergence(x/x.sum(), y/y.sum())
        else:
            record["klshuffle_reason"] = "zero_observed_shuffle_mass"
    return record, histogram


def load_observations(result_dir):
    with span('analysis.read.measurements'):
        observations = read(result_dir / "measurements.json")
    with span('analysis.read.cohort'):
        cohort = read(result_dir / "cohort.json")
    with span('analysis.cohort_index'):
        sources, pairs = {}, {}
        for item in cohort:
            sid = item["source_id"]
            if not isinstance(sid, str) or not sid or sid in sources or item["lang"] not in ("ru","en") or item["status"] not in ("ok","excluded"):
                raise ValueError(f"Invalid or duplicate cohort entry {sid}")
            if item["status"] == "excluded" and not item["reason"]:
                raise ValueError(f"Missing cohort exclusion reason for {sid}")
            sources[sid] = item
    for row in observations:
        sid, origin = row["source_id"], row["origin"]
        if sid not in sources or origin not in ("human","generated") or (sid,origin) in pairs:
            raise ValueError(f"Unmapped or duplicate measurement {sid}/{origin}")
        with span('analysis.validate_document', lang=row["lang"], origin=origin, source_id=sid):
            validate(row, sources[sid])
        pairs[sid,origin] = row
    with span('analysis.validate_signature'):
        signatures = {row["measurement_signature"] for row in observations}
        if len(signatures) > 1:
            raise ValueError("Incompatible measurement methods in one iteration")
    manifest_file = result_dir / "input/manifest.json"
    strata, strata_source = length_strata(sources, read(manifest_file) if manifest_file.is_file() else {})
    memberships = []
    for sid in sorted(sources, key=str):
        with span('analysis.membership', source_id=sid):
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
            item["quintile"] = strata[sid]
            item["strata_source"] = strata_source
            item["rank_sha256"] = sha256(("scidat.balance.v1:42:" + sid).encode("utf-8")).hexdigest()
            item["length_ratio"] = (item["generated_chars"] / item["source_chars"]
                                    if item.get("article_sha256") and item["source_chars"] else None)
            memberships.append(item)
    with span("analysis.language_balance"):
        balance(memberships)
    return memberships, pairs


def analyze(result_dir: Path, config: dict):
    result_dir = Path(result_dir)
    cfg = config["analysis"]
    validate_settings(cfg)
    memberships, pairs = load_observations(result_dir)
    docs, series = [], []
    for item in memberships:
        sid = item["source_id"]
        for origin in ("human","generated"):
            row = pairs.get((sid,origin))
            if row is None:
                continue
            with span('analysis.document_tables', source_id=sid, origin=origin, lang=row["lang"]):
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
        with span('analysis.scope', scope=scope):
            record, hist = summarize(scope, memberships, pairs, cfg)
        summary.append(record)
        histogram.extend(hist)
    out = result_dir / "tables"
    with span('analysis.write.summary_json'):
        save(out / "summary.json", summary)
    with span('analysis.write.summary_csv'):
        table(out / "summary.csv", summary[0].keys(), summary)
    with span('analysis.write.histogram_csv'):
        table(out / "histogram.csv", HIST_FIELDS, histogram)
    with span('analysis.write.documents_csv'):
        table(out / "documents.csv", DOC_FIELDS, docs)
    with span('analysis.write.windows_csv'):
        table(out / "windows.csv", WINDOW_FIELDS, series)
    with span('analysis.write.memberships_csv'):
        table(out / "memberships.csv", MEM_FIELDS, memberships)
    return summary
