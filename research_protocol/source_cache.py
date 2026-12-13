"""Allow reuse of exactly identical human records after two independent model runs."""
from pathlib import Path
import os

from pipeline.io import canonical, filehash, hexdigest, read, save
from pipeline.segment_source import open_parent

BASE = "iter002-continuation60-v1"
CHECK = "iter034b-commission60-v1"


def verified_previous(result, parent, synthetic):
    if parent is not None or synthetic:
        return parent
    work = Path(os.environ["SCIDAT_PARENT_WORKSPACE"])
    receipt = result / 'provenance' / 'source-comparison.json'
    panel = read(result / 'conditions.json')["dataset_manifest_sha256"]
    expected = {r["source_id"]:r["source_sha256"] for r in read(result / "cohort.json")}
    lineages, observations = {}, {}
    for key in (BASE, CHECK):
        original = work / 'runs' / key / 'result'
        with open_parent(work / "exports" / (key + ".zip")) as archive:
            if (archive.run_id != key or archive.conditions["synthetic"]
                    or archive.conditions['dataset_manifest_sha256'] != panel):
                raise ValueError("Invalid cache parent " + key)
            lineages[key] = archive.lineage
            if key == CHECK:
                for name, entry in archive.files.items():
                    if name.startswith(('measurement-checkpoints/', 'transformations/', 'sentence-boundaries/')):
                        if filehash(original / name) != entry["sha256"]:
                            raise ValueError("Measurement checkpoint changed")
            rows = [r for r in archive.json("measurements.json") if r["origin"] == "human"]
            if len(rows) != len(expected) or {r['source_id']:r['text_sha256'] for r in rows} != expected:
                raise ValueError("Human inputs changed")
            observations[key] = {r["source_id"]:hexdigest(canonical(r)) for r in rows}
    disagreements = sorted(i for i in expected if observations[BASE][i] != observations[CHECK][i])
    # Some first-pass records may already have been copied from the original strict arm.
    # There is no shared checkpoint between that arm and the independent V2 control.
    save(receipt, dict(parents=lineages, signatures=observations, differences=disagreements,
                       use_cache=not disagreements))
    if disagreements:
        return None
    # The standard engine checks word, language, origin, model and text digests separately
    # before it accepts any parent checkpoint. No generated text is presumed reusable.
    return work / 'runs' / CHECK / 'result'
