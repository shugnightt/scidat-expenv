"""Compare persisted ALL statistics with the upper bounds in the SciDat protocol."""
import math
from pathlib import Path

from .io import read


def target_comparisons(summary):
    reference = read(Path(__file__).with_name("report-references.json"))
    scope = reference["scope"]
    totals = [item for item in summary if item["scope"] == scope]
    if len(totals) != 1:
        raise ValueError(f"Expected one {scope} row in tables/summary.json")
    total = totals[0]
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
