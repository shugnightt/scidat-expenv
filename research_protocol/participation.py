"""Audit exposure per assigned source on verified full releases and complete SaT outputs."""
import argparse
from collections import Counter
import csv
from io import StringIO
from itertools import combinations
import os
from pathlib import Path

import numpy as np

from generation.records import digest
from measurement.bootstrap import BOOTSTRAP_SEED, REPEATS, draws_for
from pipeline.io import filehash, identifier, lock, read
from pipeline.segment_source import documents, open_parent
from pipeline.segments import MINIMUM, verify_release
from .assessment import segment_records
from .paired_grid import members
from .replication import ensure, seal
from .uncertainty import bands

VERSION = "parent-coverage-v1"
SIDES = ("human", "generated")


def arm(root, name, reference, reader=documents, serial_supplement=False):
    """Use actual releases, not a reconstruction of segments from character counts."""
    tag = name + "-gt5000-sat-v1"
    directory = root / "lab/exports/segments" / tag
    source = root / "lab/exports" / (name+".zip")
    if serial_supplement:
        from .serial import NAME
        from .serial_release import certified
        if name == NAME:
            source = certified(root, name)
    with open_parent(source) as parent:
        ensure(parent.run_id == name and not parent.conditions["synthetic"], "Unexpected parent")
        docs = reader(parent)
        release = verify_release(directory, parent, docs, expected_id=tag)
        manifest = parent.json("input/manifest.json")
        roster = {r["source_id"]:r for r in parent.json("cohort.json")}
        official = {r["source_id"]:r for r in csv.DictReader(
            StringIO(parent.bytes("tables/memberships.csv").decode("utf-8-sig")))}
        lineage = parent.lineage
    ensure(lineage["input_manifest_sha256"] == reference["input"]
           and read(root/"assessment"/name/"segments/source.json")["receipt"] == release,
           "Analysis and release differ")
    parents, pieces, links = segment_records(directory)
    linked = {(r["source_id"], r["origin"]):r for r in parents.values()}
    ensure(len(linked) == len(parents) == len(docs) and
           len(links) == len(pieces) == release["segments"] and
           set(linked) == {(i,o) for i in reference["identities"] for o in SIDES},
           "Different segment and whole rosters")
    rows = {}
    for orig in manifest["documents"]:
        i = orig["source_id"]
        c, m = roster[i], official[i]
        eligible = i in reference["identities"]
        ok = c["status"] == "ok"
        n = c["generated_chars"]
        ensure(eligible == (m["status"] == "ok") and (not eligible or ok)
               and c["source_sha256"] == orig["sha256"] and c["lang"] == m["lang"] == orig["lang"]
               and (not ok or n > 0) and (bool(m["reason"]) != eligible), "Inconsistent status")
        d = rows[i] = dict(lang=orig["lang"], quintile=orig["quintile"], ok=ok, official=eligible,
                           reason=m["reason"], chars=n, short=ok and n<=MINIMUM)
        if eligible:
            for o in SIDES:
                r = linked[i,o]
                count = len(r["segment_ids"])
                size = r["chars"]
                covered = size-r["remainder"]["chars"]
                ensure(r["article_sha256"] == reference["identities"][i][o]
                       and size == (c["source_chars"] if o=="human" else n)
                       and 0 <= covered <= size and (count>0) == (covered>0)
                       and (covered >= count*(MINIMUM+1)), "Unaccounted characters")
                d[o] = dict(n=count, chars=size, covered=covered, reason=r["remainder"]["reason"],
                            ends=digest(r["confirmed_sentence_ends"]))
    ensure(len(rows) == len(roster) == len(official) == reference["assigned"], "Lost assignments")
    return rows, dict(lineage=lineage, segments=release)


def summarize(rows):
    selected = [r for r in rows if r["official"]]
    result = dict(assigned=len(rows), completed=sum(r["ok"] for r in rows),
                  short=sum(r["short"] for r in rows), official=len(selected),
                  reasons=dict(Counter(r["reason"] for r in rows if not r["official"])))
    for o in SIDES:
        side = [r[o] for r in selected]
        sizes = [d["n"] for d in side]
        total = sum(sizes)
        result[o] = dict(segments=total, contributing=sum(n>0 for n in sizes),
                         concentration_equivalent=total**2/sum(n*n for n in sizes) if total else None,
                         counts=dict(Counter(map(str,sizes))),
                         longer_without_segment=sum(d["n"]==0 and d["chars"]>MINIMUM for d in side),
                         covered=sum(d["covered"] for d in side), characters=sum(d["chars"] for d in side))
    result["support"] = {key:sum((r["human"]["n"]>0,r["generated"]["n"]>0)==flags for r in selected)
                         for key,flags in (("both",(1,1)),("h_only",(1,0)),("g_only",(0,1)),("neither",(0,0)))}
    ensure(sum(result["support"].values())==len(selected)
           and result["support"]["both"]+result["support"]["g_only"]==result["generated"]["contributing"],
           "Incomplete support table")
    return result


def compare(first, second, weights):
    """Change in the probability of contributing any G segment, in percentage points."""
    a,b = (np.array(x, dtype=np.int64) for x in (first,second))
    ensure(a.shape==b.shape==(weights.shape[1],) and np.all(a>=0) and np.all(b>=0)
           and np.all(weights.sum(axis=1)==len(a)) and np.all(weights>=0), "Unpaired weights")
    occupied_a, occupied_b = a>0, b>0
    delta = occupied_b.astype(int)-occupied_a.astype(int)
    lost, gained = int((delta<0).sum()), int((delta>0).sum())
    changes = weights @ delta
    ensure(gained-lost == sum(delta) and np.all(np.abs(changes)<=len(a)), "Pair arithmetic")
    union = int((occupied_a|occupied_b).sum())
    both = int((occupied_a&occupied_b).sum())
    return dict(n=len(a), both=both, lost=lost, gained=gained, neither=len(a)-union,
                jaccard=both/union if union else None, pp=100*(gained-lost)/len(a),
                uncertainty_pp=bands(100*changes/len(a)), segments=int((b-a).sum()),
                uncertainty_segments=bands(weights @ (b-a)))


def compute(root, names, reader=documents, serial_supplement=False):
    chosen, spec = members(root, names)
    refs = spec["arms"]
    ensure(len({v["input"] for v in refs.values()})==1, "Different assigned panels")
    common = {p["source_id"] for p in chosen}
    data, inputs = {}, {}
    for name in names:
        data[name],inputs[name] = arm(root,name,refs[name],reader,serial_supplement)
    roster = data[names[0]]
    ensure(all(set(x)==set(roster) for x in data.values()), "Assigned set changed")
    for i in roster:
        human = [x[i]["human"] for x in data.values() if x[i]["official"]]
        ensure(all(d==human[0] for d in human), "Human boundaries or support changed")
    result = dict(names=names, inputs=inputs, code=filehash(Path(__file__)), parents=data,
                  common=sorted(common), seed=BOOTSTRAP_SEED, draws=REPEATS, populations={})
    for key, candidates in (("assigned",sorted(roster)), ("common",sorted(common))):
        out = result["populations"][key] = {}
        for scope in ("ALL","ru","en"):
            ids = [i for i in candidates if scope=="ALL" or roster[i]["lang"]==scope]
            ensure(ids,"Empty stratum")
            weights = draws_for([roster[i] for i in ids],REPEATS,BOOTSTRAP_SEED)
            cells = out[scope] = dict(arms={}, contrasts={})
            counts = {}
            for name,rows in data.items():
                group = [rows[i] for i in ids]
                summary = cells["arms"][name] = summarize(group)
                summary["quintiles"] = {str(q):summarize([d for d in group if d["quintile"]==q])
                                        for q in range(1,6)}
                counts[name] = [d["generated"]["n"] if d["official"] else 0 for d in group]
                ensure(sum(counts[name])==summary["generated"]["segments"], "Missing segments")
                print(key,scope,name,len(ids),summary["completed"],summary["official"],
                      summary["human"]["segments"],summary["generated"]["segments"],
                      summary["support"],flush=True)
            for a,b in combinations(names,2):
                cells["contrasts"][a+"->"+b] = compare(counts[a],counts[b],weights)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("study")
    parser.add_argument("names",nargs="+",type=identifier)
    parser.add_argument("--serial-supplement", action="store_true",
                        help="Bind V57 segments to the certified opening-journal supplement")
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    ensure(len(set(args.names))==len(args.names)>=2, "Distinct arms required")
    os.umask(0o077)
    target = base/"assessment"/VERSION/identifier(args.study)
    with lock(target/".lock"):
        seal(target/"summary.json", compute(base,args.names,serial_supplement=args.serial_supplement))
