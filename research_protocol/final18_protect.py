"""Protect new detector tests before committing the SciDat decision.

Work with identities only. For each native test, use fixed ranks within
each label, one example per label/group. Related samples stay embargoed.
The first 500 under each label are candidates. Re-run the cross-corpus
overlap and dependency audit before evaluation, never use a held-out
row to select a prompt, an epoch, a threshold or a training rival.
"""
from collections import Counter, defaultdict
from pathlib import Path
import os
import re
import unicodedata
from generation.records import digest
from pipeline.io import filehash, hexdigest, read
from research_reproduction.sampling import checked_manifest, stream_jsonl, native_records
from .replication import seal

TESTS = {"llmtrace-ru":"ru", "llmtrace-en":"en", "mgt1-multi":"ru", "mgt1-mono":"en"}
SALT = "SciDat-final18-transfer-sealed-v1"
SIDES = ("human","machine")


def norm(body):
    return hexdigest(" ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",body).casefold())).encode())


def identity(slug, r):
    return (("topic:"+str(r["topic_id"])) if r.get("topic_id") else slug+":"+str(r["id"]))


def previous(root):
    labels, groups, old, archives = set(),set(),set(),{}
    x = root / "external"
    for folder in (x/"runs",x/"supplementary-17-v1/runs"):
        for f in sorted(folder.glob("*/datasets/*/sample.jsonl")):
            slug = f.parent.name
            archives[str(f.relative_to(x))] = checked_manifest(f.parent)["sample_sha256"]
            for d in stream_jsonl(f):
                labels.add((slug,str(d["id"])))
                groups.add(identity(slug,d))
                old.add(norm(d["text"]))
    trace = root/"assessment/trace-chains-v1/plan.json"
    previous_topics = ["topic:"+str(r["topic"]) for p in read(trace)["panels"].values() for r in p["roster"]]
    if len(previous_topics) != 576 or not all(any(k[0]==s for k in labels) for s in TESTS):
        raise ValueError("Incomplete history")
    groups.update(previous_topics)
    return labels,groups,old,dict(samples=archives, chains=filehash(trace), topics=len(previous_topics))


def protect(root, out):
    ids, groups, old, proof = previous(root)
    rows, conflict, files = defaultdict(list), defaultdict(set), {}
    # Do not let an identical body, a previously exposed topic or opposite
    # labels cross language or corpus boundaries.
    for slug,lang in TESTS.items():
        folder = root/"external/sources"/slug
        files[slug] = {p.name:filehash(p) for p in sorted(folder.glob("*.jsonl"))}
        for d in native_records(slug,folder):
            if d["split"]!="test" or d["language"]!=lang or not d["text"].strip():
                continue
            key, label = identity(slug,d), d["label"]
            nm = norm(d["text"])
            if (slug,d["id"]) in ids or nm in old:
                groups.add(key)
            conflict[nm].add(label)
            rows[slug].append(dict(id=d["id"],label=label,lang=lang,group=key,norm=nm,
                                   sha=hexdigest(d["text"].encode()), domain=d.get("domain"),
                                   order=digest([SALT,slug,label,d["id"]])))
        print(slug,"native",dict(Counter(d["label"] for d in rows[slug])),flush=True)
    tests, reserved, protected, seen = {},set(),set(),set()
    for slug in TESTS:
        items = []
        for label in SIDES:
            chosen = set()
            for r in sorted(rows[slug],key=lambda d:d["order"]):
                if (r["label"]!=label or r["group"] in groups or r["group"] in chosen or r["group"] in reserved
                        or r["norm"] in seen or len(conflict[r["norm"]])!=1):
                    continue
                chosen.add(r["group"])
                seen.add(r["norm"])
                items.append(r)
                if len(chosen)==500:
                    break
        tests[slug]=items
        reserved.update(r["group"] for r in items)
        print(slug,"protected",dict(Counter(r["label"] for r in items)),flush=True)
    for seq in rows.values():
        protected.update(r["norm"] for r in seq if r["group"] in reserved)
    record = dict(protocol=SALT,previous=proof, sources=files,tests=tests,
                  blocked_groups=sorted(reserved),blocked_norm=sorted(protected))
    seal(out,record)
    print("sealed",filehash(out),len(reserved),len(protected),flush=True)


if __name__ == "__main__":
    protect(Path(os.environ["R"]),Path(os.environ["F"])/"protected-v1.json")
