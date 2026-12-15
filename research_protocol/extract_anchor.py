"""Resolve the sealed human boundaries used when the writer received selected passages."""
from functools import lru_cache
import os
from pathlib import Path

from generation.passages import address, checked_spans
from pipeline.io import canonical, hexdigest
from pipeline.segment_source import open_parent

FIRST = "iter042-plain120-v1"
BASE = "iter044-task120-v1"
INHERIT = "iter049-context120-v1"
DIRECT = "iter050-extract120-v1"


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def provenance(package, base):
    check(package.run_id in (INHERIT, DIRECT) and base.run_id == BASE and
          not package.conditions["synthetic"] and not base.conditions["synthetic"] and
          package.lineage["input_manifest_sha256"] == base.lineage["input_manifest_sha256"] and
          package.conditions["dataset_manifest_sha256"] == base.conditions["dataset_manifest_sha256"],
          "Source population changed")
    if package.run_id == DIRECT:
        receipt = package.json("provenance/source-comparison.json")
        check(receipt["use_cache"] is True and not receipt["differences"]
              and set(receipt["parents"]) == {FIRST, BASE}
              and receipt["parents"][BASE] == base.lineage
              and receipt["signatures"][FIRST] == receipt["signatures"][BASE],
              "Missing verified human cache")
    else:
        saved = package.json("provenance/" + BASE + "/inheritance.json")
        check({k:saved[k] for k in base.lineage} == base.lineage, "Wrong inherited notes")


def measurements(parent):
    rows = [r for r in parent.json("measurements.json") if r["origin"] == "human"]
    by_id = {r["source_id"]:r for r in rows}
    check(len(rows) == len(by_id) == 120, "Missing human observation")
    return by_id


def methods(parent, expected):
    paths = [k for k in parent.files if k.startswith("sentence-boundaries/") and k.endswith(".json")]
    entries = [parent.json(k) for k in paths]
    known = {r["method_sha256"] for r in entries}
    check(len(known) == 1 and len(entries) == len(expected)
          and {r["text_sha256"] for r in entries} == expected, "Unexpected boundary inventory")
    return known.pop()


def validate_links(package, base):
    provenance(package, base)
    originals = measurements(base)
    check(measurements(package) == originals, "Changed human measurement")
    if package.run_id == DIRECT:
        receipt = package.json("provenance/source-comparison.json")
        check(receipt["signatures"][BASE] == {k:hexdigest(canonical(v)) for k,v in originals.items()},
              "Cache census mismatch")
    cohort = package.json("cohort.json")
    docs = package.json("input/manifest.json")["documents"]
    check(len(docs) == len(cohort) == len(originals) and
          set(originals) == {s["source_id"] for s in docs} == {c["source_id"] for c in cohort} and
          all(c["status"] == "ok" for c in cohort), "Different sample")
    human = {s["sha256"] for s in docs}
    generated = {c["article_sha256"] for c in cohort}
    check(len(generated) == len(human) == 120 and human.isdisjoint(generated), "Unexpected reuse")
    method = methods(package, generated)
    source = base.json("cohort.json")
    check(methods(base, human | {r["article_sha256"] for r in source}) == method,
          "Different boundary method")
    spans = {}
    for d in docs:
        text = package.bytes("input/" + d["path"])
        sha = hexdigest(text)
        check(sha == d["sha256"] == originals[d["source_id"]]["text_sha256"]
              and text == base.bytes("input/" + d["path"]), "Different human text")
        text = text.decode()
        fragment = "sentence-boundaries/" + address(method, text)
        spans[sha] = checked_spans(text, fragment, base.json(fragment))
    for c in cohort:
        g = package.bytes(c["article_path"])
        check(hexdigest(g) == c["article_sha256"], "Different generated text")
        g = g.decode()
        name = "sentence-boundaries/" + address(method, g)
        checked_spans(g, name, package.json(name))
    return spans


@lru_cache(maxsize=1)
def linked(parent):
    path = Path(os.environ["SCIDAT_PARENT_WORKSPACE"]) / "exports" / (BASE + ".zip")
    with open_parent(path) as anchor:
        return validate_links(parent, anchor)


def verified_spans(parent, text):
    return linked(parent)[hexdigest(text.encode())]
