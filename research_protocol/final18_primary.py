"""Bind the common three-outcome external panel to the preserved full-fit panel.

An available three-outcome document is not replaced merely because a
separate global PHD or MLE fit failed. Keep the stricter panel intact.
No model requests, new measurements, redraws or changes of priority.
"""
import argparse
from collections import Counter
import math
import os
from pathlib import Path

from generation.records import digest
from pipeline.io import filehash, read
from . import final18_external as base, final18_measure as m, final18_controls as ctl
from . import final18_explain as explain
from .replication import seal
from .assessment import ensure

PRIMARY = base.HOME / "final18-primary-v1"
AUDITS = base.HOME / "final18-primary-checks-v1"
MAIN = ("tts", "perturbation", "shuffle")
GLOBAL = {"mle", "phd", "mle_k", "diagnostic"}
LANGUAGES = ("en", "ru")
SIDES = ("human", "generated")


def key(d):
    return d["source_id"], d["origin"], d["text_sha256"]


def rescue(value):
    """Promote only an intact, finite triple with solely auxiliary failures."""
    if value["usable"]:
        ensure(not value["missing"] and all(math.isfinite(value[k]) for k in MAIN),
               "Contradictory status")
        return value
    why = set(value["missing"])
    if not why or not why.issubset(GLOBAL):
        return value
    ensure(all(value.get(k) is not None and math.isfinite(value[k]) for k in MAIN)
           and value["tts"] > 0 and all(0 <= value[k] <= 2 for k in MAIN[1:]),
           "Not a global-only missing record")
    return dict(value, usable=True, missing=[], auxiliary_missing=value["missing"])


def archived_missing(slug, plan):
    """Replay the same source and duplicate checks for records omitted before storage."""
    if not plan.get("archive"):
        return []
    old, proof = base.old_rows(slug)
    ensure(proof == plan["archive"], "Old source files changed")
    suspect = [v for a, b, v in old.values() if v and not v["usable"] and rescue(v)["usable"]]
    if not suspect:
        return []
    ensure(not plan.get("cycle"), "Rebuild paired cycle before using these observations")
    protected = read(base.HOME/"protected-v1.json")
    groups, witness, _ = base.scan(slug, (set(protected["blocked_norm"]), set(protected["blocked_groups"])))
    ensure(proof == witness, "Historical inputs changed")
    out = []
    for rows in groups.values():
        for d in rows:
            v = d["value"]
            if v and not v["usable"] and rescue(v)["usable"]:
                out.append(d)
    return out


def attach_measurements(slug, plan, pool, run):
    area = base.OUT / slug
    paths = sorted((area / "measurement").glob("part-*/values.json"))
    ensure(run["rounds"] == [filehash(p) for p in paths], "Missing or changed batch")
    keyed = {key(r): r for r in pool}
    ensure(len(keyed) == len(pool), "Duplicate pool member")
    for p in paths:
        ticket, result = read(p.parent/"request.json"), read(p)
        records = result["values"]
        ensure(digest(ticket["ordered"]) == result["identity"] and
               digest(records) == result["sha"] and ticket["method"] == result["method"],
               "Invalid batch proof")
        for (i, c, lang, h), v in zip(ticket["ordered"], records, strict=True):
            doc = keyed[i, c, h]
            ensure(not doc["value"] and doc["lang"] == lang and i == v["source_id"]
                   and v["method"] == ticket["method"], "Incorrect measurement link")
            doc["value"] = v
    if "paired" in plan:
        return lambda rows: ctl.collect(rows, plan["paired"])
    return lambda rows: m.assemble(rows, plan["cycle"])


def coverage(rows):
    return dict(
        splits=dict(Counter(d["origin"]+"/"+d["split"] for d in rows)),
        order=dict(Counter(d["origin"]+"/"+str(d["priority"][1]) for d in rows)),
        auxiliary=dict(Counter("+".join(sorted(d["value"]["auxiliary_missing"])) for d in rows
                               if d["value"].get("auxiliary_missing"))),
        with_both_global=sum(all(d["value"].get(k) is not None for k in ("phd", "mle"))
                             and not d["value"].get("auxiliary_missing") for d in rows),
        methods=dict(Counter(d["value"]["method"] for d in rows)),
        groups=len({d["group"] for d in rows}))


def compare(slug, lang, docs, baseline, dest, witnesses):
    """Recalculate all statistics only if the set changed; always verify the decomposition."""
    old = read(baseline)
    old_keys = {key(v) for v in old["roster"]}
    new_keys = {key(v) for v in docs}
    n = len(docs)
    ensure(n == 1000 and len(old_keys) == len(new_keys) == n, "External denominator")
    changed = new_keys != old_keys
    values = m.evaluate(docs) if changed else old["metrics"]
    rows = [{k: v for k, v in d.items() if k != "text"} for d in docs]
    result = dict(plan=filehash(dest/"plan.json"), roster=rows, metrics=values, coverage=coverage(docs),
                  reference=filehash(baseline), replaced=len(new_keys-old_keys), parents=witnesses)
    p = dest/(lang+"-complete.json")
    seal(p, result)
    print(slug, lang, "n", n, "restored", result["replaced"], "before/after",
          *[[round(r[k], 7) for k in m.FIELDS] for r in (old["metrics"], values)], flush=True)
    return p


def verify_changes(slug, lang):
    path = PRIMARY/slug/(lang+"-complete.json")
    label = read(path)
    cases = {}
    for d in label["roster"]:
        ensure(d["value"]["usable"] and d["lang"] == lang, "Missing row")
        r = {k: d[k] for k in ("source_id", "origin", "group", "lang", "text_sha256", "norm", "split")}
        r.update({k: d["value"][k] for k in MAIN})
        cases[key(d)] = r
    fn = AUDITS/slug/(lang+"-trace.json")
    if not fn.is_file():
        outstanding = set(cases)
        for k, f in explain.transformations(base.OUT/slug):
            if k in outstanding:
                cases[k]["change"] = explain.trace_case(cases[k], f)
                outstanding.remove(k)
            if not outstanding:
                break
        ensure(not outstanding, "Missing change witness")
        seal(fn, dict(source=filehash(path), rows=list(cases.values())))
    data = read(fn)
    ensure(data["source"] == filehash(path) and len(data["rows"]) == 1000, "Different trace")
    return data["rows"]


def track(slug):
    area, dest = base.OUT/slug, PRIMARY/slug
    plan, pool = m.load(slug)
    run = read(area/"execution.json")
    parent = filehash(area/"plan.json")
    collect = attach_measurements(slug, plan, pool, run)
    groups, missing = collect(pool)
    ensure(not missing, "Unfinished measurement")
    langs = sorted(run["complete"])
    ensure(langs and all(l in LANGUAGES for l in langs), "Wrong languages")
    for lang in langs:
        baseline = read(area/(lang+"-complete.json"))
        docs = [d for side in SIDES for d in groups[lang, side]]
        ensure(baseline["plan"] == parent and baseline["roster"] ==
               [{k: v for k, v in d.items() if k != "text"} for d in docs],
               "Cannot reproduce the original selection")
    extras = archived_missing(slug, plan)
    if extras:
        ensure(not plan.get("cycle") and not plan.get("paired"), "Unsupported case")
        pool = sorted(pool + extras,
                      key=lambda d: (d["lang"], d["origin"], d["priority"], d["source_id"]))
    for d in pool:
        if d["value"]:
            d["value"] = rescue(d["value"])
    groups, missing = collect(pool)
    ensure(not missing, "This change would need a new measurement")
    dest.mkdir(parents=True, exist_ok=True)
    parents = dict(input=parent, execution=filehash(area/"execution.json"))
    seal(dest/"plan.json", dict(parents=parents, code=filehash(Path(__file__)),
                                 additions=[list(key(d)) for d in extras], slug=slug))
    for lang in langs:
        docs = [d for side in SIDES for d in groups[lang, side]]
        compare(slug, lang, docs, area/(lang+"-complete.json"), dest, parents)
    return langs


def audit(slug):
    """Keep English and Russian LLMTrace files separate until the ALL recomputation."""
    tracks = (("llmtrace-ru", "ru"), ("llmtrace-en", "en")) if slug == "llmtrace" else [
        (slug, lang) for lang in LANGUAGES if (PRIMARY/slug/(lang+"-complete.json")).is_file()]
    roots, combined, changed = {}, [], False
    for name, lang in tracks:
        path = PRIMARY/name/(lang+"-complete.json")
        label = read(path)
        roots[lang] = filehash(path)
        changed |= bool(label["replaced"])
        rows = verify_changes(name, lang)
        combined.extend(rows)
        target = AUDITS/slug/(lang+"-audit.json")
        if not target.is_file():
            seal(target, dict(roots={lang: roots[lang]}, **explain.decompose(rows, label["metrics"])))
        ensure(read(target)["roots"] == {lang: roots[lang]}, "Reference drift")
    if len(roots) == 2:
        old = base.OUT/slug/"all-complete.json"
        ref = read(old)["metrics"]
        ensure(len({r["norm"] for r in combined}) == 2000, "Repeated bilingual subject")
        if changed:
            # Scalar geometry and histogram checks use the same complete token counts.
            docs = []
            for name, lang in tracks:
                _, pool = m.load(name)
                for d in pool + archived_missing(name, read(base.OUT/name/"plan.json")):
                    docs.append(d)
            lookup = {key(d): d for d in docs}
            texts = [dict(lookup[key(d)], value=d["value"]) for name, lang in tracks
                     for d in read(PRIMARY/name/(lang+"-complete.json"))["roster"]]
            ref = m.evaluate(texts)
        seal(PRIMARY/slug/"all-complete.json", dict(roots=roots, reference=filehash(old), metrics=ref))
        target = AUDITS/slug/"all-audit.json"
        if not target.is_file():
            seal(target, dict(roots=roots, **explain.decompose(combined, ref)))
        ensure(read(target)["roots"] == roots, "Changed ALL inputs")
        print(slug, "all", [round(ref[k], 7) for k in m.FIELDS], flush=True)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slug", nargs="+", choices=sorted(set(base.SLUGS) | set(ctl.READERS) | {"llmtrace"}))
    args = cli.parse_args()
    base.runtime()
    for slug in args.slug:
        for name in (("llmtrace-ru","llmtrace-en") if slug == "llmtrace" else [slug]):
            track(name)
        audit(slug)


if __name__ == "__main__":
    main()
