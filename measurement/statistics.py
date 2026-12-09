"""Class distributions on original observations. All logarithms are natural."""
import hashlib
import math
from collections import defaultdict

import numpy as np
from scipy.stats import wasserstein_distance

from pipeline.io import canonical


def delta_shift(mean_h, mean_g):
    """Signed reaction, scientific missing reason, and direction of a logarithmic limit."""
    if mean_h is None or mean_g is None:
        return None, "missing_class_observations", None
    if not all(math.isfinite(x) and 0 <= x <= 2 for x in (mean_h, mean_g)):
        raise ValueError("Invalid mean cosine distance")
    if mean_h == 0 or mean_g == 0:
        direction = ("undefined" if mean_h == mean_g else
                     "negative_infinity" if mean_h == 0 else "positive_infinity")
        return None, "nonpositive_mean", direction
    return math.log(mean_h) - math.log(mean_g), None, None


def tts_histogram(h, g, *, bins=12, edges=None, alphas=(0.5, 1e-6)):
    h, g = (np.array(list(group), dtype=np.float64) for group in (h, g))
    both = np.concatenate((h, g))
    if not np.isfinite(both).all() or type(bins) is not int or bins < 2:
        raise ValueError("Invalid TTS observations or bin count")
    if edges is None:
        if len(both):
            low, high = min(both), max(both)
            edges = np.linspace(low, high if high > low else low + 1, bins + 1)
        else:
            edges = []
    edges = np.asarray(edges, dtype=np.float64)
    if len(edges) and (len(edges) != bins + 1 or not np.isfinite(edges).all()
                       or not (np.diff(edges) > 0).all()):
        raise ValueError("Invalid frozen TTS bin edges")
    if len(both) and (not len(edges) or min(both) < edges[0] or max(both) > edges[-1]):
        raise ValueError("Observed TTS outside the frozen grid")
    hc, gc = (np.histogram(group, edges)[0] if len(edges) else np.array([], dtype=int)
              for group in (h, g))
    result = {"edges": edges.tolist(), "counts_h": hc.tolist(), "counts_g": gc.tolist(),
              "n_h": len(h), "n_g": len(g), "profiles": [],
              "empty_h": np.flatnonzero(hc == 0).tolist(), "empty_g": np.flatnonzero(gc == 0).tolist(),
              "one_sided_empty": np.flatnonzero((hc == 0) != (gc == 0)).tolist(),
              "wasserstein": float(wasserstein_distance(h, g)) if len(h) and len(g) else None}
    for alpha in alphas:
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Invalid histogram pseudocount")
        p, q = ((counts + alpha) / (size + bins * alpha) if size else None
                for counts, size in ((hc, len(h)), (gc, len(g))))
        row = dict.fromkeys(("forward", "reverse", "sum", "value", "jsd", "tv",
                             "contributions_hg", "contributions_gh", "reason"))
        row.update(alpha=alpha, p=None if p is None else p.tolist(), q=None if q is None else q.tolist())
        if p is None or q is None:
            row["reason"] = "no_valid_tts_in_one_or_both_classes"
        else:
            ratio = np.log(p) - np.log(q)
            hg, gh = p * ratio, -q * ratio
            forward, reverse = max(0., math.fsum(hg)), max(0., math.fsum(gh))
            mid = (p + q) / 2
            row.update(forward=forward, reverse=reverse, sum=forward+reverse, value=abs(forward-reverse),
                       jsd=max(0., math.fsum(p*np.log(p/mid) + q*np.log(q/mid))/2),
                       tv=math.fsum(abs(p-q))/2, contributions_hg=hg.tolist(), contributions_gh=gh.tolist())
        result["profiles"].append(row)
    return result


def _rank(*fields):
    return hashlib.sha256(canonical(fields)).digest()


def index_shuffle(rows, *, seed=42, alignments=128, epsilon=1e-10):
    """Balance independent classes within language, then permute each independently."""
    if not math.isfinite(epsilon) or epsilon <= 0 or type(alignments) is not int or alignments < 1:
        raise ValueError("Invalid index shuffle parameters")
    cells, seen = defaultdict(list), set()
    for row in rows:
        lang, origin, doc = row["lang"], row["origin"], row["source_id"]
        occurrence = row.get("occurrence", 0)
        key = (lang, origin, doc, occurrence)
        if (lang not in {"ru", "en"} or origin not in {"human", "generated"} or not isinstance(doc, str)
                or not doc or type(occurrence) is not int or occurrence < 0 or key in seen):
            raise ValueError("Invalid or repeated index shuffle observation")
        seen.add(key)
        value = row["shuffle"]
        if value is not None:
            if not math.isfinite(value) or not 0 <= value <= 2:
                raise ValueError("Invalid cosine shift")
            cells[lang, origin].append((doc, occurrence, float(value)))
    origins = ("human", "generated")
    members, groups = [], {}
    for lang in ("en", "ru"):
        size = min(len(cells[lang, origin]) for origin in origins)
        for origin in origins:
            chosen = sorted(cells[lang, origin], key=lambda v: (_rank("select", seed, lang, origin, *v[:2]), v[:2]))[:size]
            groups[lang, origin] = chosen
            members.extend({"lang":lang, "origin":origin, "source_id":doc, "occurrence":occ}
                           for doc, occ, _ in chosen)
    n = len(members) // 2
    result = {"value": None, "low": None, "high": None, "reason": None, "n_h": n, "n_g": n,
              "members": members, "alignments": [], "raw": {}, "seed": seed, "epsilon": epsilon,
              "schedule": {"algorithm": "sha256-canonical-json-v1", "languages": ["en", "ru"],
                           "rank_fields": ["alignment", "seed", "lang", "source_id", "origin", "occurrence"],
                           "first": 0, "count": alignments}}
    for origin in origins:
        values = [v for (lang, cls), items in groups.items() if cls == origin for _, _, v in items]
        result["raw"][origin] = {"sum": math.fsum(values), "mean": math.fsum(values)/n if n else None,
                                 "zero_fraction": values.count(0)/n if n else None,
                                 "quantiles_025_50_975": np.quantile(values,[.025,.5,.975]).tolist() if n else []}
    if not n or any(not result["raw"][o]["sum"] for o in origins):
        result["reason"] = "no_shared_language_with_both_classes" if not n else "zero_raw_shuffle_mass"
        return result
    for turn in range(alignments):
        orders, masses = [], []
        for origin in origins:
            ordered = []
            for lang in ("en", "ru"):
                group = sorted(groups[lang,origin], key=lambda r: (_rank(turn, seed, lang, r[0], origin, r[1]), r[:2]))
                ordered.extend((lang, doc, occ, v) for doc, occ, v in group)
            orders.append([v[:3] for v in ordered])
            shifts = np.array([v[3] for v in ordered]) + epsilon
            masses.append(shifts / math.fsum(shifts))
        p, q = masses
        value = max(0., math.fsum(p * (np.log(p) - np.log(q))))
        result["alignments"].append({"alignment": turn, "order_sha256": _rank(orders).hex(), "value": value})
    low, midpoint, high = np.quantile([r["value"] for r in result["alignments"]], [.025,.5,.975])
    return {**result, "value":float(midpoint), "low":float(low), "high":float(high)}
