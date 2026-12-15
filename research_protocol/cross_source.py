"""Exact high-overlap joins at a fixed Jaccard cutoff, without sampling or sketches."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import os
from pathlib import Path
import re
import unicodedata

from pipeline.io import filehash, hexdigest, lock, read
from pipeline.iteration import sources_from
from .fresh_input import PACKAGE, PANELS, normalized
from .measured_panel import NAME, panel
from .paired_panel import external
from .panel import PARENT
from .prospective import roles_for
from .replication import seal, ensure

ID = "cross-source-5gram-v1"


def shingles(text):
    words = re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",text).casefold())
    return {" ".join(words[i:i+5]) for i in range(len(words)-4)}


def prefix(s):
    # For similarity >= 4/5, at most floor(len(s)/5) items may be absent from the other set.
    return sorted(s)[:len(s)//5+1]


class Join:
    def __init__(self):
        self.payload = {}
        self.lengths = {}
        self.buckets = defaultdict(list)
        self.lookup = defaultdict(list)
        self.links = []
        self.probes = self.candidates = 0

    @lru_cache(maxsize=32)
    def materialize(self, key):
        return shingles(self.payload[key])

    def add(self, key, text, keep=True):
        ensure(key not in self.payload and text, "Repeated index key or empty input")
        words, sha = shingles(text), normalized(text)
        k = len(words)
        anchors = prefix(words)
        candidates = set(self.lookup.get(sha, ()))
        for term in anchors:
            for j in self.buckets.get(term,()):
                m = self.lengths[j]
                if 5*min(k,m) >= 4*max(k,m):
                    candidates.add(j)
        self.probes += len(self.payload)
        self.candidates += len(candidates)
        for j in sorted(candidates):
            shared = len(self.materialize(j) & words)
            union = k + self.lengths[j] - shared
            exact = sha == normalized(self.payload[j])
            if exact or (union and 5*shared >= 4*union):
                self.links.append(dict(left=j, right=key, shared=shared, union=union, exact=exact))
        if keep:
            self.payload[key] = text
            self.lengths[key] = k
            for term in anchors:
                self.buckets[term].append(key)
            self.lookup[sha].append(key)


def distribution(rows):
    counts = defaultdict(Counter)
    for r in rows:
        t = r["text"]
        cell = counts[r["lang"]+"/"+str(r["label"])]
        cell.update(n=1, dash=int(any(c in t for c in "—–")), em=int("—" in t), en=int("–" in t),
                    hyphen=int("-" in t), space_hyphen=int(" - " in t))
    return {k:dict(v) for k,v in counts.items()}


def register(index, meta, scope, role, group, sid, label, sha, text, keep=True):
    key = str(len(meta))
    ensure(hexdigest(text.encode()) == sha, "Changed text")
    meta[key] = dict(scope=scope, role=role, group=group, sid=sid, label=label, sha=sha)
    index.add(key,text,keep)


def study(root):
    samples, cfg = panel(root)
    src = root/"checks"/(PACKAGE+".json")
    admission = read(src)
    index, meta, signals = Join(), {}, {}
    seen = {}
    for arm, parts in samples.items():
        for role,rows in parts.items():
            signals[arm+"/"+role] = distribution(rows)
            for d in rows:
                sid = d["source_id"]
                if not d["label"]:
                    if sid in seen:
                        ensure(seen[sid] == (d["sha"],d["group"],role), "Shared H changed")
                        continue
                    seen[sid] = (d["sha"],d["group"],role)
                register(index,meta,"common" if not d["label"] else arm,role,d["group"],sid,
                         d["label"],d["sha"],d["text"])
    ensure(len(seen)==314 and len(meta)==942, "Wrong measured roster")
    old = root/"vault"/PARENT/"result/input"
    ensure(filehash(old/"manifest.json") == admission["parents"]["result"], "Different old sources")
    _, prior = sources_from(old)
    for row in prior:
        sid = row["source_id"]
        if sid in seen:
            ensure((row["sha256"],row["duplicate_group"]) == seen[sid][:2], "History mismatch")
        else:
            register(index,meta,"prior","history",row["duplicate_group"],sid,0,row["sha256"],row["text"])
    print("old and measured",len(meta),len(index.links),flush=True)
    for part in PANELS:
        base = root/"datasets"/part
        ensure(filehash(base/"manifest.json")==admission["panels"][part]["manifest_sha256"],
               "Fresh input changed")
        _, fresh = sources_from(base)
        roles = roles_for(fresh,part,admission["roles"])
        for d in fresh:
            sid = d["source_id"]
            register(index,meta,part,roles[sid]["role"],d["duplicate_group"],sid,0,d["sha256"],d["text"])
        print("joined",part,len(meta),len(index.links),flush=True)
    for slug, spec in sorted(cfg["external"].items()):
        rows = external(root,slug,spec)
        for r in rows:
            register(index,meta,slug,"external",r["group"],r["source_id"],r["label"],r["sha"],r["text"],False)
        print("queried",slug,len(rows),index.candidates,len(index.links),flush=True)
    report = dict(code=filehash(Path(__file__)),split=filehash(root/NAME/"split.json"),
                  admission=filehash(src),probes=index.probes,candidates=index.candidates,signals=signals,
                  cases=meta,edges=index.links)
    seal(root/"assessment"/ID/"report.json",report)
    print("probes",index.probes,"candidates",index.candidates,"links",len(index.links),flush=True)
    for k,v in signals.items():
        print(k,{s:(x["n"],x["dash"],x["space_hyphen"]) for s,x in v.items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    with lock(root/"assessment"/ID/".lock"):
        study(root)
