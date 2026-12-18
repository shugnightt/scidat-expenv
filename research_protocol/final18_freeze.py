"""Assemble the registered final18 roster before calculating any cross-block scores.

Two distinct passes. First, attest technical evidence, reading and coverage, then
seal eligibility, losses and the ordered roster. A later pass may publish scores
only for the already sealed order. An unreviewed delivery is never a substitute.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import zipfile

from generation.records import digest
from pipeline.archive import MANIFEST
from pipeline.io import filehash, read
from pipeline.iteration import sources_from
from . import final18_reader as reader, final18_delivery as review, final18_explain as explain
from . import final18_measure as m, night18_score as audit
from .assessment import ensure
from .final18_build import BLOCKS, PILOT, DESIGN
from .final18_protect import norm
from .replication import seal

ROOT, HOME = reader.ROOT, reader.HOME
PROOF = HOME/"final18-block-checks-v1"
OUT = HOME/"final18-frozen-v1"
LANGS = ("ru", "en")
SIDES = ("human", "generated")
QUOTAS = {(l, q, role): need for l in LANGS for q in range(1, 6)
          for role, need in (("train", 80), ("test", 20))}


def cell(r):
    return r["lang"], r["quintile"], r["role"]


def status_key(key):
    return "/".join(str(v) for v in key)


def proof_file(name):
    return PROOF/(name+".json")


def verify_archive(name):
    parents, raw, original, refs, method, sha = audit._block(ROOT, name)
    audit._evaluate(original, raw, refs)
    label = HOME/(name+".verified.json")
    witness = read(label)
    ensure(witness["sha"] == sha and witness["method"] == method == m.V10_SIGNATURE
           and witness["usable_before_balance"]*2 == len(raw), "Archive does not match verification")
    result = ROOT/"lab/runs"/name/"result"
    with zipfile.ZipFile(ROOT/"lab/exports"/(name+".zip")) as z:
        entries = {d["path"]: d["sha256"] for d in json.loads(z.read(MANIFEST))["files"]}
    for k in ("measurements.json", "generation/snapshot.json", "input/manifest.json"):
        ensure(filehash(result/k) == entries[k], "Different archived measurement input")
    current = read(result/"measurements.json")
    index = {(t["source_id"], t["origin"]): t for t in current}
    ensure(len(index) == len(current), "Duplicate measurement rows")
    _, originals = sources_from(result/"input")
    source = {r["source_id"]: r for r in originals}
    cohort = {d["source_id"]: d for d in read(result/"cohort.json")}
    out = {}
    for parent in parents:
        sid = parent["source_id"]
        src = source[sid]
        c = cohort[sid]
        item = dict(source_id=sid, lang=src["lang"], group=src["duplicate_group"],
                    publication=str(src["elibID"]), quintile=src["quintile"], block=name,
                    h=src["sha256"], g=parent["article_sha256"], norm_h=norm(src["text"]),
                    norm_g=None, delivery=c["reason"], valid=False, missing=[], values={})
        if c["status"] == "ok":
            body = (result/c["article_path"]).read_bytes().decode("utf-8")
            ensure(reader.bodysha(body) == item["g"], "Published text changed")
            item["norm_g"] = norm(body)
            for side, expected in zip(SIDES, (item["h"], item["g"]), strict=True):
                key = sid, side
                d = index.pop(key)
                ensure(d["text_sha256"] == expected and d["lang"] == src["lang"]
                       and d["measurement_signature"] == method, "Identity mismatch")
                value = m.review_row(d, full=True)
                if value["usable"]:
                    ensure(key in raw and raw[key]["tokens"] == value["n_tokens"] and all(
                        math.isclose(value[k], raw[key][k], abs_tol=1e-12, rel_tol=0)
                        for k in ("tts", "perturbation", "shuffle")), "Discrepancy with archived table")
                    change = "transformations/"+d["transformation_signature"]+".json"
                    ensure(entries[change] == filehash(result/change), "Changed SaT/lexical trace")
                    value["change"] = explain.trace_case(d, result/change)
                else:
                    item["missing"].extend(side+"/"+r for r in value["missing"])
                item["values"][side] = value
            item["valid"] = not item["missing"] and parent["status"] == "ok"
        else:
            ensure(c["status"] == "excluded" and item["delivery"] and not item["g"],
                   "Missing delivery reason")
        out[sid] = item
    ensure(not index and len(out) == len(cohort) == len(source), "Unbound measurements")
    record = dict(archive=sha, verification=filehash(label), input=entries["input/manifest.json"],
                  evidence=entries["measurements.json"], protocol=filehash(Path(__file__)), items=out)
    seal(proof_file(name), record)
    print(name, "verified", len(out), "complete pairs", sum(v["valid"] for v in out.values()), flush=True)
    return record


def check_review(name, proof):
    p = review.OUT/"read"/(name+".json")
    checked = read(p)
    ensure(checked["ticket"]["readback"] == filehash(reader.OUT/name/"readings.json") and
           checked["ticket"]["inputs"]["input/manifest.json"] == proof["input"] and
           checked["ticket"]["script"] == filehash(Path(review.__file__)), "Changed review input")
    rr = {d["source_id"]: d for d in checked["rows"]}
    ensure(len(rr) == len(checked["rows"]) and rr.keys() == proof["items"].keys(), "Different assignments")
    for sid, row in rr.items():
        doc = proof["items"][sid]
        ensure(all(doc[k] == row[k] for k in ("h", "lang", "quintile", "block", "delivery")) and
               doc["g"] == row.get("g"), "Published identity mismatch")
        if doc["g"]:
            ensure(row["review"]["status"] in ("pass", "reject", "hold"), "Unread document")
            doc["reading"] = row["review"]["status"]
            doc["evidence"] = digest([doc["h"], doc["g"], row["review"]["readings"]])
        else:
            doc["reading"] = None
    return filehash(p)


def apply_dispositions(items, findings):
    """Only localized, documented resolutions of held cases or additional exclusions."""
    for sid, rec in findings.items():
        d = items[sid]
        ensure(d["reading"] in ("pass", "hold") and rec["evidence"] == d["evidence"]
               and rec["status"] in ("pass", "reject") and rec["reason"].strip() and
               rec["basis"].strip() and rec.get("protocol"), "Missing review evidence")
        ensure(rec["status"] == "reject" or d["reading"] == "hold", "Not a disputed case")
        d["resolution"] = rec["status"]


def choose(order, items, quotas):
    """No fields containing numerical measurements are referenced during selection."""
    selected, ledger, used = [], [], set()
    seen = set()
    human_norms = {d["norm_h"] for d in items.values()}
    ensure(len(human_norms) == len(items), "Canonical duplicate human source")
    fills = Counter()
    for ref in order:
        sid = ref["source_id"]
        ensure(sid not in seen and sid in items, "Duplicate or missing candidate")
        seen.add(sid)
        d = items[sid]
        ensure(all(ref[k] == d[k] for k in
                   ("block", "source_id", "lang", "quintile", "h", "group", "publication")),
               "Wrong assignment")
        c = cell(ref)
        decision = d.get("resolution", d["reading"])
        if d["delivery"]:
            verdict = "delivery"
        elif not d["valid"]:
            verdict = "measurement"
        elif decision != "pass":
            ensure(decision in ("hold", "reject"), "No decision")
            verdict = decision
        elif d["norm_g"] in human_norms or d["norm_g"] in used:
            verdict = "duplicate"
        elif fills[c] >= quotas[c]:
            verdict = "surplus"
        else:
            ensure(d["g"] and d["norm_g"], "Missing generated identity")
            verdict = "selected"
            selected.append(sid)
            fills[c] += 1
            used.add(d["norm_g"])
        ledger.append(dict(ref, g=d["g"], result=verdict, reason=d["delivery"], missing=d["missing"],
                           reading=d["reading"], adjudication=d.get("resolution")))
    ensure(seen == set(items) and all(0 <= fills[k] <= n for k,n in quotas.items()), "Invalid counts")
    return selected, ledger, {status_key(k): n-fills[k] for k,n in quotas.items()}


def load_verified(names, recheck=False):
    items, proof = {}, {}
    for name in names:
        path = proof_file(name)
        record = verify_archive(name) if recheck or not path.is_file() else read(path)
        ensure(record["verification"] == filehash(HOME/(name+".verified.json"))
               and record["archive"] == read(HOME/(name+".verified.json"))["sha"]
               and record["protocol"] == filehash(Path(__file__)), "Cached coverage changed")
        review_hash = check_review(name, record)
        ensure(not set(record["items"]).intersection(items), "Duplicate parent")
        items.update(record["items"])
        proof[name] = dict(coverage=filehash(path), review=review_hash)
    return items, proof


def roster(names, resolutions=None, publish=False):
    items, proofs = load_verified(names, recheck=publish)
    base = ROOT/"checks"/(DESIGN+".json")
    design = read(base)
    order = [r for r in design["members"] if r["block"] in names]
    ensure(all(len({r[k] for r in order}) == len(order) for k in ("publication","group","h","source_id")),
           "Nonunique input publications")
    adjudication = read(resolutions) if resolutions else {}
    apply_dispositions(items, adjudication)
    selected, losses, deficits = choose(order, items, QUOTAS)
    for lang in LANGS:
        d = [z for z in losses if z["lang"] == lang]
        print(lang, dict(Counter(z["result"] for z in d)), {k: v for k,v in deficits.items()
                                                           if k.startswith(lang) and v}, flush=True)
    if publish:
        ensure(not any(deficits.values()) and len(selected) == 1000, "Insufficient audited data")
        for c in QUOTAS:
            ensure(sum(cell(z)==c and z["result"]=="selected" for z in losses) == QUOTAS[c],
                   "Selection counting error")
        plan = dict(design=filehash(base), protocol=filehash(Path(__file__).with_name("final18.md")),
                    roster_code=filehash(Path(__file__)), parents=proofs, selected=selected, ledger=losses,
                    adjudication=adjudication)
        seal(OUT/"plan.json", plan)
        print("SEALED", filehash(OUT/"plan.json"), flush=True)
    return selected, items


def bind_rows(selected, items, ledger):
    assigned = {r["source_id"]: r for r in ledger if r["result"] == "selected"}
    ensure(set(assigned) == set(selected) and len(assigned) == len(selected), "Selection key drift")
    out = []
    for sid in selected:
        doc, ref = items[sid], assigned[sid]
        ensure(doc["valid"] and doc["g"] == ref["g"] and doc["h"] == ref["h"], "Changed article")
        for side, mark in zip(SIDES, ("h", "g"), strict=True):
            v = doc["values"][side]
            ensure(v["usable"] and v["source_id"] == sid and v["method"] == m.V10_SIGNATURE,
                   "Missing full diagnostic")
            out.append(dict(source_id=sid, origin=side, lang=ref["lang"], text_sha256=ref[mark],
                            group="scidat/elib/"+ref["publication"], duplicate_group=ref["group"],
                            norm=doc["norm_"+mark], role=ref["role"], split=ref["role"],
                            quintile=ref["quintile"], block=ref["block"], value=v))
    return out


def numeric(docs):
    return [dict(source_id=d["source_id"], origin=d["origin"], lang=d["lang"],
                 text_sha256=d["text_sha256"], group=d["group"], norm=d["norm"],
                 quintile=d["quintile"], block=d["block"], role=d["role"],
                 tokens=d["value"]["n_tokens"],
                 **{k: d["value"][k] for k in ("tts", "perturbation", "shuffle","change")}) for d in docs]


def published():
    path = OUT/"plan.json"
    frozen = read(path)
    names = sorted(frozen["parents"])
    items, proofs = load_verified(names)
    ensure(proofs == frozen["parents"] and frozen["roster_code"] == filehash(Path(__file__)),
           "Changed evidence or code since freeze")
    base = ROOT/"checks"/(DESIGN+".json")
    ensure(frozen["design"] == filehash(base), "New candidates appeared")
    order = [d for d in read(base)["members"] if d["block"] in names]
    apply_dispositions(items, frozen["adjudication"])
    selected, ledger, missing = choose(order, items, QUOTAS)
    ensure(frozen["ledger"] == ledger and frozen["selected"] == selected and not any(missing.values()),
           "Failed independent roster replay")
    docs = bind_rows(selected, items, ledger)
    ensure(len({d["norm"] for d in docs}) == len(docs) == 2000, "Output duplicate")
    roots = {}
    for lang in (*LANGS, "all"):
        data = [d for d in docs if lang == "all" or d["lang"] == lang]
        point = m.evaluate(data)
        parent = filehash(path)
        case = OUT/(lang+"-complete.json")
        entry = dict(plan=parent, metrics=point)
        if lang == "all":
            entry["roots"] = roots
        else:
            entry["roster"] = data
            ensure(Counter((d["origin"], d["role"]) for d in data) ==
                   {(s, r): n for s in SIDES for r, n in (("train", 400), ("test", 100))},
                   "Role balance changed")
        seal(case, entry)
        if lang != "all":
            roots[lang] = filehash(case)
        result = explain.decompose(numeric(data), point)
        seal(OUT/(lang+"-audit.json"), dict(parent=filehash(case), **result))
        print("final", lang, len(data), [round(point[k], 8) for k in m.FIELDS], flush=True)
    seal(OUT/"release.json", dict(plan=filehash(path), articles=2000,
                                 hashes={p.name:filehash(p) for suffix in ("-complete", "-audit")
                                         for p in OUT.glob("*"+suffix+".json")}))


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("op", choices=("pilot", "audit", "inventory", "freeze", "report"))
    cli.add_argument("--first", type=int, default=1)
    cli.add_argument("--last", type=int, default=1)
    cli.add_argument("--decisions", type=Path)
    args = cli.parse_args()
    ensure(1 <= args.first <= args.last <= len(BLOCKS), "Bad range")
    if args.op == "pilot":
        verify_archive(PILOT)
    elif args.op == "audit":
        for name in BLOCKS[args.first-1:args.last]:
            verify_archive(name)
    elif args.op == "report":
        published()
    else:
        ensure(args.first == 1, "Cannot omit earlier assignments")
        roster(BLOCKS[:args.last], args.decisions, args.op == "freeze")


if __name__ == "__main__":
    main()
