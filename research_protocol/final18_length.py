"""Whole-document lengths and analytical controls for the shuffle statistic.

Read only the frozen full documents. No modification of main rosters.
"""
import argparse
import math
import os
from pathlib import Path

import numpy as np

from generation.records import digest
from pipeline.io import filehash, read
from .assessment import ensure
from .final18_bootstrap import SIDES, EXT, SCIDAT
from .replication import seal

STUDY = "final18-length-v1"
HOME = Path(os.environ.get("F", "."))

TRACE = HOME/"final18-primary-checks-v1"
LANGS = ("ru", "en")
EPS = 1e-10
CUTS = (10, 25, 50, 100, 400, 800, 1000, 1750, 2250)


def expected(blocks, epsilon=EPS):
    """E[KL(P||Q)] for independent permutations within each language.

    P and Q have a single denominator each, even under pooling.
    KL across language totals + P-weighted within-language contributions
    of H relative to uniform, then uniform relative to G. No rank draws.
    """
    ensure(blocks and math.isfinite(epsilon) and epsilon > 0, "Invalid distribution")
    vecs = {}
    for lang, (h, g) in blocks.items():
        p, q = (np.array(r, dtype=float) for r in (h, g))
        ensure(p.ndim == q.ndim == 1 and p.size == q.size > 0 and
               all(np.all(np.isfinite(v) & (v >= 0)) for v in (p, q)), "Invalid masses")
        vecs[lang] = p+epsilon, q+epsilon
    totals = [math.fsum(t[i].sum() for t in vecs.values()) for i in (0, 1)]
    parts = {}
    for lang, (h, g) in vecs.items():
        n = len(h)
        a, b = h.sum()/totals[0], g.sum()/totals[1]
        p, q = h/h.sum(), g/g.sum()
        # Generalised KL between language totals; nonnegative and same sum as KL.
        cross = float(a*math.log(a/b)-a+b)
        left = float(a * np.dot(p, np.log(n*p)))
        right = float(-a * np.mean(np.log(n*q)))
        total = cross + left + right
        reference = float(np.dot(a*p, np.log(a*p)) - a*np.mean(np.log(b*q)) - a+b)
        ensure(abs(reference-total) < 1e-11 and min(cross, left, right) > -1e-12,
               "Shuffle expectation decomposition")
        parts[lang] = dict(n=n, mass=[float(a), float(b)], language=cross,
                           human=left, generated=right, total=total)
    return dict(mean=math.fsum(r["total"] for r in parts.values()), terms=parts)


def quant(seq):
    a = np.array(seq)
    ensure(len(a) and np.isfinite(a).all() and (a >= 0).all(), "Missing length")
    return dict(n=len(a), p=np.quantile(a, [0, .1, .25, .5, .75, .9, 1]).tolist(),
                at_least={str(k): int(sum(a >= k)) for k in CUTS})


def profile(rows):
    arms = [[d for d in rows if d["origin"] == side] for side in SIDES]
    h, g = arms
    ensure(len(h) == len(g) and len(h) in (500, 1000), "Different primary denominators")
    blocks = {lang: [[d["shuffle"] for d in r if d["lang"] == lang] for r in arms]
              for lang in sorted(set(d["lang"] for d in rows))}
    w1 = {k:float(np.mean(np.abs(np.sort([d[k] for d in h])-np.sort([d[k] for d in g]))))
          for k in ("shuffle", "perturbation", "tts")}
    info = {}
    for side, part in zip(SIDES, arms, strict=True):
        changes = [r["change"] for r in part]
        tokens = [r["tokens"] for r in part if r["tokens"] is not None]
        info[side] = dict(words=quant([c["n"] for c in changes]),
                          sentences=quant([c["n_sent"] for c in changes]),
                          tokens=quant(tokens) if len(tokens) == len(part) else None,
                          short=sum(c["n_sent"] == 2 for c in changes),
                          identity=sum(c["unchanged"] for c in changes),
                          zero_shuf=sum(r["shuffle"] == 0 for r in part),
                          zero_lex=sum(r["perturbation"] == 0 for r in part),
                          inert_lex=sum(c["lex_same"] for c in changes),
                          long_both=sum(c["n"] >= 1000 and c["n_sent"] >= 50 for c in changes))
    return dict(n=len(h), roster=digest(sorted((d["origin"],d["source_id"],d["text_sha256"])
                                                for d in rows)),
                lengths=info, w1=w1, expected=expected(blocks))


def read_base(slug, lang):
    name = slug+"-"+lang if slug == "llmtrace" else slug
    path = (SCIDAT if slug == "scidat" else EXT/name)/(lang+"-complete.json")
    label = read(path)
    ensure(label["plan"] == filehash(path.parent/"plan.json"), "Parent drift")
    rows = []
    mapping = {}
    if slug != "scidat":
        linked = read(TRACE/name/(lang+"-trace.json"))
        ensure(linked["source"] == filehash(path), "Transformation drift")
        mapping = {(d["origin"],d["source_id"],d["text_sha256"]):d["change"]
                   for d in linked["rows"]}
        ensure(len(mapping) == len(linked["rows"]) == 1000, "Inconsistent witness count")
    for d in label["roster"]:
        v = d["value"]
        ensure(d["lang"] == lang and v["usable"], "Incomplete measurement")
        key = d["origin"], d["source_id"], d["text_sha256"]
        change = v["change"] if slug == "scidat" else mapping.pop(key)
        fields = {k:d[k] for k in ("origin","lang","source_id","group","norm","text_sha256")}
        rows.append(dict(fields, tokens=v.get("n_tokens"), change=change, tts=v["tts"],
                         perturbation=v["perturbation"], shuffle=v["shuffle"]))
    ensure(not mapping and len(rows) == 1000 and len({d["norm"] for d in rows}) == 1000,
           "Invalid base roster")
    return rows, filehash(path), label["metrics"]


def report(slug, lang, docs, original, ref):
    record = profile(docs)
    ensure(ref["n"] == [record["n"]]*2 and ref["n_index"] == record["n"],
           "Coverage mismatch")
    stats = {k:ref[k] for k in ("kl_tts", "delta", "kl_shuffle")}
    seal(HOME/STUDY/slug/(lang+".json"), dict(code=filehash(Path(__file__)),
         design=filehash(Path(__file__).with_suffix(".md")), original=original,
         point=stats, **record))
    h, g = (record["lengths"][s] for s in SIDES)
    print(slug, lang, *[[r[k]["p"][3] for r in (h, g)] for k in ("words", "sentences")],
          "short", [r["short"] for r in (h,g)], "zero", [r["zero_shuf"] for r in (h,g)],
          "median & E", round(stats["kl_shuffle"], 6), round(record["expected"]["mean"], 6),
          "W1", round(record["w1"]["shuffle"], 8), flush=True)


def run(slug):
    inputs, roster = {}, []
    for lang in LANGS:
        name = slug+"-"+lang if slug == "llmtrace" else slug
        if slug != "scidat" and not (EXT/name/(lang+"-complete.json")).exists():
            continue
        docs, inputs[lang], ref = read_base(slug, lang)
        roster.extend(docs)
        report(slug, lang, docs, inputs[lang], ref)
    ensure(inputs, "Missing language panels "+slug)
    if len(inputs) == 2:
        path = (SCIDAT if slug == "scidat" else EXT/slug)/"all-complete.json"
        ensure(read(path)["roots"] == inputs, "Changed ALL roster")
        report(slug, "all", roster, inputs, read(path)["metrics"])


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slug", nargs="+")
    args = cli.parse_args()
    for slug in args.slug:
        ensure(slug and all(c.isalnum() or c in "-_" for c in slug)
               and slug not in ("llmtrace-ru", "llmtrace-en"), "Use native competition names")
        run(slug)


if __name__ == "__main__":
    main()
