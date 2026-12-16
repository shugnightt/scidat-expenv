"""Reuse identical H measurements only after two independent verified full releases.

Copied into generation/study_reuse.py in each eligible checkout. A missing
reference, or a request that could reuse a generated article, disables reuse.
If an integrity check fails, abort. All G texts are measured independently.
"""
import os
from pathlib import Path

from pipeline.io import canonical, hexdigest, read, save


def previous_for_sources(result, parent, synthetic):
    if parent is not None or synthetic:
        return parent
    from .study_sources import BASE, CHECK, verified_previous

    work = Path(os.environ["SCIDAT_PARENT_WORKSPACE"])
    receipt = result / "provenance/source-comparison.json"
    files = [work.parent / "checks" / (key + "-delivery.json") for key in (BASE, CHECK)]
    if not all(p.is_file() for p in files):
        save(receipt, dict(use_cache=False, reason="independent_releases_unavailable"))
        return None
    originals = read(work / "runs" / CHECK / "result/cohort.json")
    current = read(result / "cohort.json")
    if len(originals) != 80 or len(current) != 80:
        raise ValueError("Need two complete cohorts")
    if {r["article_sha256"] for r in originals} & {r["article_sha256"] for r in current}:
        save(receipt, dict(use_cache=False, reason="identical_generated_text"))
        return None
    return verified_previous(result, None, False)


def verify_human(result, records):
    receipt = result / "provenance/source-comparison.json"
    if receipt.exists():
        info = read(receipt)
        if info["use_cache"]:
            from .study_sources import BASE, CHECK
            rows = {r["source_id"]: hexdigest(canonical(r)) for r in records if r["origin"] == "human"}
            if (len(rows) != 80 or info["differences"]
                    or not rows == info["signatures"][BASE] == info["signatures"][CHECK]):
                raise ValueError("Human measurements differ from references")
