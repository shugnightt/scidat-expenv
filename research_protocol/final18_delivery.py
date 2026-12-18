"""Audit final18 deliveries separately from measurements. Nothing here changes admission."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import os
from pathlib import Path
import re
import numpy as np

from generation.records import digest
from pipeline.io import filehash, read
from pipeline.iteration import sources_from
from . import final18_archive as audit, final18_diagnostics as diag
from . import final18_reader as reader, final18_quality as q
from .assessment import ensure
from .final18_build import BLOCKS, PILOT
from .replication import seal

OUT = reader.HOME / "final18-deliveries-v1"
RULE = re.compile(r"(?m)^[ \t]*(?:-{3,}|_{3,}|\*{3,})[ \t]*\r?$")
SUBSETS = (("raw", ()), ("headings", ("heading",)), ("bold", ("heading", "bold")),
           ("published", ("heading", "bold", "italic")))


def progression(data):
    ensure(data["language"] == "en", "Expected an English delivery")
    raw = data["RAW"]
    edits = q.edits(raw)
    ensure(data["removed_ranges"] == [list(x) for x in edits], "Different edit positions")
    versions = {k: q.unmark(raw, edits, enabled) for k, enabled in SUBSETS}
    ensure(versions["raw"] == q.fold(raw) and versions["published"] == data["PUBLISHED"]
           == q.render_en({"raw": raw}) and all(q._WORD.findall(v) == q._WORD.findall(raw)
                                               for v in versions.values()), "Lexical drift")
    return versions


def structural(raw):
    lines = raw.splitlines()
    flags = {
        "rule": bool(RULE.search(raw)),
        "hyphens": bool(re.search(r"(?m)^[ \t]*-{3,}[ \t]*\r?$", raw)),
        "table": bool(q._table(raw) or any(t.strip().startswith("|") and
                                          t.strip().endswith("|") for t in lines)),
        "bullet": bool(re.search(r"(?m)^[ \t]*[+*][ \t]+", raw)),
        "quote": bool(re.search(r"(?m)^[ \t]*>[ \t]+", raw)),
        "fence": bool(re.search(r"(?m)^[ \t]*~{3,}", raw)),
    }
    return [k for k, present in flags.items() if present]


def rule_counterfactual(response, src):
    """Diagnostic upper bound on possible over-rejection, never an approved cleanup."""
    raw, n = RULE.subn("", response["raw"])
    if not n:
        return None
    changed = dict(response, raw=raw, normalized=q.fold(raw))
    ensure(q._WORD.findall(raw) == q._WORD.findall(response["raw"]), "Lost lexical content")
    return q.reason_en("article", changed, src, None) or "technical_pass"


def attempt_summary(path, src, item):
    lang = src["lang"]
    ledger = audit.journals(path, src)
    articles = []
    opened = next((t["response"]["normalized"] for t in ledger
                   if t["stage"] == "opening" and t["state"] == "succeeded"), None)
    for t in ledger:
        resp = t.pop("response")
        ensure(t["state"] in ("succeeded", "rejected", "failed"), "Nonterminal request")
        if t["stage"] != "article" or t["state"] == "failed":
            continue
        reason = (q.reason_en("article", resp, src, None) if lang == "en" else
                  q.reason_ru("article", resp, src, None, opened))
        ensure(t["reason"] == reason and (reason is None) == (t["state"] == "succeeded"),
               "Different delivery decision")
        if lang == "en":
            t["structures"] = structural(resp["raw"])
            if reason:
                t["without_rule"] = rule_counterfactual(resp, src)
        articles.append(t)
    for stage in ("summary", "opening", "article"):
        part = [r for r in ledger if r["stage"] == stage]
        answers = [r for r in part if r["state"] != "failed"]
        ensure(0 <= len(answers) <= 6 and all(t["state"] == "rejected" for t in answers[:-1])
               and [r["seq"] for r in part] == list(range(1, len(part)+1)), "Retry policy drift")
    ensure(bool(item) == any(t["state"] == "succeeded" for t in articles), "Status mismatch")
    if item is None:
        ensure(any(sum(t["stage"] == st and t["state"] == "rejected" for t in ledger) == 6
                   for st in ("summary", "opening", "article")), "No exhaustion witness")
    row = dict(source_id=src["source_id"], lang=lang, quintile=src["quintile"],
               h=src["sha256"], H=audit.summary(src["text"]), G=None, journal=ledger,
               first_article=bool(item and len(articles)==1),
               first_all=bool(item and all(t["state"]=="succeeded" for t in ledger)))
    if item:
        g = item["PUBLISHED"]
        row.update(g=reader.bodysha(g), G=audit.summary(g), compare=audit.similarity(src["text"], g),
                   content=digest(item), edited=Counter(c[2] for c in item.get("removed_ranges", [])))
        if lang == "en":
            versions = progression(item)
            row["states"] = {k: reader.bodysha(v) for k, v in versions.items()}
            row["before"] = audit.summary(versions["raw"])
    return row


def verify_reading(name, inputs):
    hashes, records, data = inputs
    folder = reader.OUT / name
    cfg, wire = reader.config()
    plan = read(folder/"plan.json")
    report = read(folder/"readings.json")
    ensure(plan["block"] == name and plan["study"] == reader.STUDY
           and plan["wire"] == wire and plan["configuration"] == digest(cfg)
           and plan["template"] == filehash(reader.PROMPT) and plan["hashes"] == hashes
           and plan["policy"] == filehash(Path(q.__file__)) and records == plan["records"]
           and plan["implementation"] == filehash(Path(reader.__file__))
           and report["plan"] == filehash(folder/"plan.json") and report["decisions"].keys() == data.keys(),
           "Different blind reading inputs")
    results = {}
    counts = Counter()
    for sid, v in data.items():
        rr, cost, status, task = reader.gather(name, sid, v, records[sid], wire)
        check = dict(status=status, readings=rr, cost=cost)
        ensure(not task and status in ("pass", "reject", "hold")
               and check == report["decisions"][sid], "Divergent reading")
        results[sid] = check
        counts[v["language"]+"/"+status] += 1
    ensure(counts == report["counts"], "Count mismatch")
    return results


def collect(name, with_readings=True):
    path = reader.ROOT / "lab/runs" / name / "result"
    inputs = reader.inputs(name)
    hashes, records, data = inputs
    _, docs = sources_from(path/"input")
    checks = verify_reading(name, inputs) if with_readings else None
    decisions = {r["source_id"]: r for r in read(path/"cohort.json")}
    rows = []
    for src in docs:
        sid = src["source_id"]
        row = attempt_summary(path, src, data.get(sid))
        row.update(block=name, delivery=decisions[sid]["reason"])
        if sid in records:
            row.update(flags=records[sid]["flags"], random_control=records[sid]["random_control"])
            if checks is not None:
                row["review"] = checks[sid]
        rows.append(row)
    sessions = sorted((path/"generation/sessions").glob("*.json"))
    reports = [read(f) for f in sessions]
    ensure(sum(d["attempts_started"] for d in reports) == sum(len(r["journal"]) for r in rows)
           and all(d["peak_open_streams"] <= 20 and d["peak_active_requests"] <= 20 and
                   not d["open_streams"] and not d["active_requests"] for d in reports)
           and sum(d["status"] == "complete" for d in reports) == 1, "Session total mismatch")
    ticket = dict(inputs=hashes, script=filehash(Path(__file__)),
                  sessions={p.name: filehash(p) for p in sessions})
    if with_readings:
        ticket["readback"] = filehash(reader.OUT/name/"readings.json")
    return ticket, rows


def sensitivity(rows):
    if not rows:
        return {}
    base = diag.layout_score(rows)
    changed = deepcopy(rows)
    for row in changed:
        for side in ("H", "G"):
            row[side]["dashes"] = 0
    minus_dash = diag.layout_score(changed)
    for row in changed:
        for side in ("H", "G"):
            for f in ("punct", "doubles", "quotes", "colons", "dots", "semis", "brackets"):
                row[side][f] = 0
    return dict(n=len(rows), layout=base, no_dash=minus_dash,
                without_punctuation=diag.layout_score(changed),
                rates={c: {f: float(np.mean([r[c][f]*1000/max(1, r[c]["chars"]) for r in rows]))
                           for f in diag.LAYOUT} for c in ("H","G")})


def rate(rows):
    valid = [r for r in rows if r["G"]]
    result = diag.summarize(rows)
    all_jobs = [t for r in rows for t in r["journal"]]
    answers = [t for t in all_jobs if t["stage"] == "article"]
    rejected = [t for t in answers if t["state"] == "rejected"]
    readers = [r["review"] for r in valid if r.get("review")]
    costs = [t for r in readers for t in r["cost"]]
    result.update(
        first_article=sum(r["first_article"] for r in valid),
        first_all=sum(r["first_all"] for r in valid),
        changed=sum(bool(r.get("edited")) for r in valid),
        structures=dict(Counter("+".join(t.get("structures", [])) for t in rejected)),
        if_no_rule=dict(Counter(t["without_rule"] for t in rejected if t.get("without_rule"))),
        would_pass_sources=sum(any(t.get("without_rule") == "technical_pass" for t in r["journal"])
                               for r in rows if not r["G"]),
        flags=dict(Counter(f for r in valid for f in r["flags"])),
        checks=dict(Counter(r["status"] for r in readers)),
        first_read=dict(Counter(r["readings"][0].get("code", "invalid") for r in readers)),
        concerns=dict(Counter(t.get("code", "invalid") for r in readers for t in r["readings"]
                              if t["verdict"] != "pass")),
        calls_reader=len(costs), sums_reader={k: sum(t.get(k) or 0 for t in costs)
                                            for k in ("prompt", "completion")},
        reader_usage=sum(all(t.get(k) is not None for k in ("prompt", "completion")) for t in costs))
    if not valid:
        result.update(attempts=len(all_jobs),
                      sums={k: sum(t[k] or 0 for t in all_jobs) for k in ("secs","prompt","completion")})
    first = [r for r in valid if r.get("review") and r["random_control"]]
    result["reread"] = dict(n=len(first), verdicts=dict(Counter(
        "/".join(j["verdict"] for j in r["review"]["readings"][:2]) for r in first)))
    return result


def summarize(rows):
    report = {}
    by_language = defaultdict(list)
    for r in rows:
        by_language[r["lang"]].append(r)
    for lang, subset in by_language.items():
        valid = [d for d in subset if d["G"]]
        passed = [d for d in valid if d.get("review", {}).get("status") == "pass"]
        report[lang] = dict(total=rate(subset), technical=sensitivity(valid), passed=sensitivity(passed),
                            by_length={str(q): rate([r for r in subset if r["quintile"] == q])
                                       for q in range(1, 6)})
    return report


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--technical", action="store_true")
    cli.add_argument("--first", type=int, default=1)
    cli.add_argument("--last", type=int, default=1)
    args = cli.parse_args()
    ensure(1 <= args.first <= args.last <= len(BLOCKS), "Wrong delivery series")
    names = [PILOT] if args.pilot else BLOCKS[args.first-1:args.last]
    folder = OUT / ("technical" if args.technical else "read")
    rows = []
    for name in names:
        ticket, docs = collect(name, not args.technical)
        seal(folder/(name+".json"), dict(ticket=ticket, rows=docs))
        rows.extend(docs)
    info = summarize(rows)
    seal(folder/(names[0]+"--"+names[-1]+".json"), info)
    for lang, part in info.items():
        v = part["total"]
        print(lang, {k: v.get(k) for k in ("assigned", "articles", "first_article", "first_all",
              "attempts", "changed", "if_no_rule", "would_pass_sources", "checks", "first_read", "reread")},
              flush=True)


if __name__ == "__main__":
    main()
