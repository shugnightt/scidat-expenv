"""Independent arithmetic and coverage checks on unaltered observations.

Rebuild all three reported point estimates without the project aggregators.
All calculations use Python standard-library scalar routines. No selection
among estimates, no replacement of the primary values and no new texts.
"""
import argparse
from bisect import bisect_right
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

from .priority_whole import IDS, PREFIX
from .assessment import ensure

STUDY = "replicate-control-260-v1"
SIDES = ("human", "generated")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def same(a, b):
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)


def check_windows(root):
    folder = root / PREFIX
    records, report = {}, {}
    for idx, name in enumerate(IDS):
        sub = folder / name / "windows"
        raw = sub / "records.jsonl.gz"
        signature = read(sub / "receipt.json")
        ensure(sha(raw) == signature["records"], "Changed stage")
        count = tokens = windows = 0
        with gzip.open(raw, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                tag = (r["source_id"], r["origin"])
                cov = r["token_coverage"]
                n = cov["n_tokens"]
                intervals = r["windows"]
                ensure(r["measurement_signature"] == signature["method"] and
                       cov["tokens_covered"] == n >= 100 and cov["input_sha256"] == r["text_sha256"]
                       and r["window_coverage"]["covered"] == n, "Incomplete coverage")
                starts = list(range(0, n-99, 32))
                if starts[-1] != n-100:
                    starts.append(n-100)
                ensure([(p["start"], p["end"]) for p in intervals] == [(i, i+100) for i in starts],
                       "Missing native window or last token")
                ensure(all(p["value"] is not None and math.isfinite(p["value"]) for p in intervals)
                       and same(statistics.fmean(p["value"] for p in intervals), r["tts"]), "Window mean")
                ensure((idx, tag) not in records, "Duplicated document")
                records[idx, tag] = (r["text_sha256"], n, len(starts), r["tts"])
                tokens += n
                windows += len(starts)
                count += 1
        ensure(count == signature["n"] == (259 if idx else 520), "Document count")
        ref = folder / "assessment" / name / "whole" / "observations.jsonl"
        used = set()
        for line in ref.read_bytes().splitlines():
            item = json.loads(line)
            tag = item["source_id"], item["origin"]
            key = (idx if item["origin"] == "generated" else 0, tag)
            ensure(key not in used and records[key] ==
                   (item["text_sha256"], item["tokens"], item["windows"], item["tts"]), "Window join")
            used.add(key)
        ensure(len(used) == (518 if idx else 520), "Incomplete joint records")
        report[name] = dict(n=count, tokens=tokens, windows=windows, sources=signature["records"])
        print("verified full coverage", name, count, tokens, windows, flush=True)
    return report


def rank(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).digest()


def kl(p, q):
    return math.fsum(x * math.log(x/y) for x, y in zip(p, q, strict=True))


def scalar(rows, *, available_delta=False):
    for k in ("tts", "shuffle", "perturbation"):
        ensure(all((available_delta and k == "perturbation" and r[k] is None) or
                   (r[k] is not None and math.isfinite(r[k])) for r in rows), "Incomplete data: "+k)
    groups = {o: [r for r in rows if r["origin"] == o] for o in SIDES}
    vh, vg = [[r["tts"] for r in groups[o]] for o in SIDES]
    lo, hi = min(vh + vg), max(vh + vg)
    ensure(hi > lo, "Degenerate grid")
    cuts = [lo + j * ((hi-lo)/12) for j in range(1, 12)]
    def hist(v):
        count = Counter(bisect_right(cuts, x) for x in v)
        return [(count[i] + .5)/(len(v)+6) for i in range(12)]
    p, q = map(hist, [vh, vg])
    forward, reverse = kl(p,q), kl(q,p)
    h, g = [statistics.fmean(r["perturbation"] for r in groups[o] if r["perturbation"] is not None)
            for o in SIDES]
    order_mass = {o: [] for o in SIDES}
    for lang in ("en", "ru"):
        candidates = {o: [r for r in groups[o] if r["lang"] == lang] for o in SIDES}
        n = min(map(len, candidates.values()))
        for o, pop in candidates.items():
            items = sorted(pop, key=lambda x: (rank("select",42,lang,o,x["source_id"],0),x["source_id"]))[:n]
            order_mass[o].extend(items)
    def ordered(seq, draw):
        values = [r["shuffle"] + 1e-10 for r in sorted(seq, key=lambda r:
                  (r["lang"], rank(draw,42,r["lang"],r["source_id"],r["origin"],0),r["source_id"]))]
        total = math.fsum(values)
        return [v/total for v in values]
    score = statistics.median(kl(*[ordered(order_mass[o], turn) for o in SIDES]) for turn in range(128))
    all_t = sorted(set(vh + vg))
    ch, cg = map(Counter, (vh,vg))
    a = b = 0
    pieces = []
    for x, y in zip(all_t[:-1], all_t[1:], strict=True):
        a += ch[x]
        b += cg[x]
        pieces.append((y-x)*abs(a/len(vh)-b/len(vg)))
    auc = {}
    for key in ("tts", "perturbation", "shuffle", "tokens"):
        left, right = [[r[key] for r in groups[o] if r[key] is not None] for o in SIDES]
        auc[key] = math.fsum((x>y) + .5*(x==y) for x in right for y in left) / (len(left)*len(right))
    return dict(kl_tts=abs(forward-reverse), forward=forward, reverse=reverse, delta=math.log(h/g),
                kl_shuffle=score, wasserstein=math.fsum(pieces), auc_greater=auc)


def audit(root, fmt, stage):
    folder = root / PREFIX if stage == "early" else root
    info = dict(stage=stage, format=fmt, inputs={}, values={}, program=sha(Path(__file__)))
    if fmt == "whole":
        info["windows"] = check_windows(root)
    panels = {}
    common = None
    for name in IDS:
        directory = folder / "assessment" / name
        source = directory / fmt / "observations.jsonl"
        full = directory / "whole" / "observations.jsonl"
        keys = set()
        for d in (source, full):
            ensure(sha(d) == read(d.parent/"summary.json")["observations_sha256"], "File integrity")
        rows = [json.loads(x) for x in source.read_bytes().splitlines()]
        panels[name] = [r for r in rows if r["official"]]
        for line in full.read_bytes().splitlines():
            row = json.loads(line)
            if row["official"] and row["origin"] == "human":
                keys.add((row["source_id"],row["text_sha256"],row["lang"]))
        common = keys if common is None else common & keys
        info["inputs"][name] = sha(source)
    ensure(len(common) == 256, "Expected 256 shared parents")
    for scope in ("ALL","RU","EN"):
        data = folder / "assessment/uncertainty" / STUDY / fmt / scope / "summary.json"
        ref = read(data)
        ids = sorted(i for i,_,lang in common if scope == "ALL" or scope == lang.upper())
        ensure(ids == ref["parents"], "Changed sample")
        current = info["values"][scope] = {}
        expected = set(ids)
        for name in IDS:
            part = [r for r in panels[name] if r["pair_id"] in expected]
            result = scalar(part)
            point = ref["arms"][name]["point"]
            ensure([sum(r["origin"]==s for r in part) for s in SIDES] == point["n"], "Lost observation")
            ensure(ref["arms"][name]["input_sha256"] == info["inputs"][name], "Analysis provenance")
            for key, x in result.items():
                if key != "auc_greater":
                    ensure(same(point[key],x), "Independent check failed: "+key)
            print(scope, name[:7], point["n"], *[round(result[k],7) for k in
                  ("kl_tts","delta","kl_shuffle","wasserstein")],
                  "rank", *[round(y,6) for y in result["auc_greater"].values()], flush=True)
            current[name] = result
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("early","official"))
    parser.add_argument("format", choices=("whole","segments"))
    opt = parser.parse_args()
    os.umask(0o077)
    root = opt.root.resolve(strict=True)
    result = audit(root, opt.format, opt.stage)
    path = root / "checks" / ("independent-primary-v1-" + opt.stage + "-" + opt.format + ".json")
    if path.exists():
        ensure(read(path)==result, "Different verification result")
    else:
        with path.open("x", encoding="utf-8") as f:
            json.dump(result,f,ensure_ascii=False,allow_nan=False)
    print("verified", opt.stage, opt.format, flush=True)
