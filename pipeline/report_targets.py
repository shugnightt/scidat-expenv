"""Compare persisted ALL statistics with the upper bounds in the SciDat protocol."""
import math
from pathlib import Path

from .io import read


def target_comparisons(summary, conditions=None):
    reference = read(Path(__file__).with_name("report-references.json"))
    scope = reference["scope"]
    totals = [item for item in summary if item["scope"] == scope]
    if len(totals) != 1:
        raise ValueError(f"Expected one {scope} row in tables/summary.json")
    total = totals[0]
    if conditions and "metric_profiles" in conditions:
        from research_reproduction.targets import compare_target
        targets = conditions["settings"]["analysis"].get("targets")
        rows = []
        for key, field, label in (("kl_tts", "kltts", "KL_TTS"), ("delta_shift", "delta_shift", "|Δ_shift|"),
                                  ("kl_shuffle", "klshuffle_index", "KL_shuffle · индексный")):
            profile = conditions["metric_profiles"][key]
            observed = total.get(field)
            decision = compare_target(targets, key, observed, profile["sha256"])
            limit, status = decision["threshold"], decision["status"]
            value = abs(observed) if key == "delta_shift" and observed is not None else observed
            matched = decision["passed"] is not None
            reason = None
            if status == "threshold_unavailable":
                reason = targets["metrics"][key]["reason"] if targets else "benchmark_targets_not_frozen"
            elif status == "observation_unavailable":
                reason = total.get(field + "_reason") or total.get("reason")
            rows.append(dict(metric=field, scope=scope, label=label, operator="<=", observed=observed,
                             compared=value, limit=limit, gap=value-limit if matched else None,
                             status=status, reason=reason, profile_sha256=profile["sha256"],
                             target_profile_sha256=targets["metrics"][key]["profile"]["sha256"] if targets else None,
                             **{"pass": decision["passed"]}))
        return dict(schema_version=2, scope=scope, rows=rows,
                    benchmark_id=targets and targets["benchmark_id"], targets_sha256=targets and targets["sha256"],
                    method="Медианы основных оценок пригодных дорожек проверенного бенчмарка RU/EN.",
                    reference_population="Состав, охват и исключения фиксирует паспорт ориентиров.",
                    protocol_source="Исторические значения опубликованных строк описаны отдельно.",
                    source_url=reference["source_url"])
    reference["method"] = "Историческое численное сравнение с медианами опубликованных строк Gritsai. Сопоставимость процедур не установлена."
    for row in reference["rows"]:
        metric = row["metric"]
        observed = total[metric]
        if observed is not None and (type(observed) not in (int, float) or not math.isfinite(observed)):
            raise ValueError(f"Invalid {scope} value for {metric}: {observed!r}")
        compared = observed
        if observed is not None and row["comparison_transform"] == "absolute":
            compared = abs(observed)
        passed = None
        gap = None
        status = "unavailable"
        reason = None
        if compared is None:
            reason = total.get(f"{metric}_reason") or total.get("reason") or "missing_observation"
        else:
            passed = compared <= row["limit"]
            gap = compared - row["limit"]
            status = "met" if passed else "above"
        row.update(scope=scope, observed=observed, compared=compared, gap=gap, status=status, reason=reason)
        row["pass"] = passed
    return reference
