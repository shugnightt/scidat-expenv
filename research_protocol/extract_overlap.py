"""Trace exact G word matches to selected passages, other H spans, and the actual brief."""
import argparse
from itertools import combinations
import os
from pathlib import Path
import statistics

from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from .assignment import PARENT
from .extract_cache import audit, ID as AUDIT
from .extract_plan import TASK, EXTRACT
from .independence import delta, matches, read_arm
from .replication import ensure, seal
from .writing import grams, words, stage_info

ID = "passage-overlap-50-v1"
ARMS = (PARENT, TASK, EXTRACT["task-extract"], EXTRACT["extract-only"])


def split_words(h, spans):
    """Retain the breaks between passages, even for consecutive sentences."""
    given, rest = [], []
    offset = 0
    tokens = []
    for a,b in spans:
        ensure(offset<=a<b<=len(h), "Invalid passage offsets")
        rest.append(words(h[offset:a]))
        given.append(words(h[a:b]))
        tokens.extend(rest[-1])
        tokens.extend(given[-1])
        offset = b
    rest.append(words(h[offset:]))
    tokens.extend(rest[-1])
    ensure(tokens==words(h), "A passage boundary splits a normalized lexical item")
    return given,rest


def positions(g, parts, k):
    """A union of G positions, with no synthetic match across passage boundaries."""
    vocab = {item for part in parts for item in grams(part,k)}
    return {j for i,item in enumerate(grams(g,k)) if item in vocab for j in range(i,i+k)}


def trace(h, g, spans, brief, shown, k):
    original, article = words(h), words(g)
    ensure(k>0 and original and article, "Empty input or window")
    chosen, rest = split_words(h,spans)
    all_h = positions(article,[original],k)
    inside = positions(article,chosen,k)
    outside = positions(article,rest,k)
    in_note = positions(article,[words(brief)],k)
    in_material = (inside if shown else set()) | in_note
    runs,n = matches(original,article,k)
    ensure(inside | outside <= all_h and n==len(all_h), "Inconsistent coverage")
    for parts,mask in ((chosen, inside),(rest,outside)):
        check = set()
        for seq in parts:
            blocks,_ = matches(seq,article,k)
            for block in blocks:
                check.update(range(block["g"],block["g"]+block["length"]))
        ensure(check==mask,"Wrong selected or unselected positions")
    return dict(words=len(article), h=len(all_h), chosen=len(inside), rest=len(outside),
                both=len(inside & outside), boundary_only=len(all_h-inside-outside),
                chosen_only=len(inside-outside), other_only=len(outside-inside),
                brief=len(in_note), visible=len(in_material), h_unseen=len(all_h-in_material),
                longest=max((r["length"] for r in runs),default=0))


def collect(root,name,addresses,final):
    base = root/"lab/runs"/name/"result"
    ref,meta = read_arm(root,name,final)
    shown = name in EXTRACT.values()
    has_note = name!=EXTRACT["extract-only"]
    raw = read(base/"cohort.json")
    ensure(len(raw)==len(addresses)==120 and {r["source_id"] for r in raw}==set(addresses), "Assignment loss")
    results = {}
    for row in raw:
        sid = row["source_id"]
        pin = addresses[sid]
        if sid not in ref:
            continue
        check = ref[sid]
        h,g = [base.joinpath(*safe_parts(row[t+"_path"])).read_bytes().decode() for t in ("source","article")]
        ensure(hexdigest(h.encode())==pin["sha256"]==check["h"] and hexdigest(g.encode())==check["g"],
               "Inputs changed")
        spans = pin["chosen"]
        excerpts = [h[a:b] for a,b in spans]
        ensure(digest(excerpts)==pin["passages"],"Wrong content at registered offsets")
        req,response = stage_info(base,sid,"article")
        actual = req["payload"]["messages"][-1]["content"]
        note = stage_info(base,sid,"summary")
        brief = note[1]["normalized"] if note else ""
        ensure(response["normalized"]==g and bool(brief)==has_note and brief in actual
               and (not shown or all(segment in actual for segment in excerpts)), "Wrong presented material")
        d = {str(k):trace(h,g,spans,brief,shown,k) for k in (10,50)}
        ensure(d["10"]["h"]/check["words"]==check["g_from_h_10"]
               and d["50"]["h"]==check["copy50"], "Different word coverage from independence audit")
        results[sid] = dict(lang=row["lang"], h=check["h"], g=check["g"], repeat50=check["repeat50"],
                            spans=d, brief=digest(brief), message=digest(req["payload"]))
    return dict(meta=meta,shown=shown,has_note=has_note,rows=results)


def describe(items):
    def group(window):
        out = {}
        for k in ("h","chosen","rest","both","boundary_only","chosen_only","other_only","brief","visible","h_unseen"):
            values = [d[k]/d["words"] for d in window]
            out[k] = dict(any=sum(v>0 for v in values), mean=statistics.mean(values),
                          median=statistics.median(values), maximum=max(values),
                          weighted=sum(d[k] for d in window)/sum(d["words"] for d in window))
        return out
    if not items:
        return None
    return dict(n=len(items),repeat50=sum(r["repeat50"] for r in items),
                longest=max(d["spans"]["10"]["longest"] for d in items),
                metrics={k:group([r["spans"][k] for r in items]) for k in ("10","50")})


def compute(root,controls):
    inputs = {}
    chosen = {}
    for mode,name in EXTRACT.items():
        pin = root/"checks"/(name+"-preflight.json")
        d = read(pin)
        ensure(d["mode"]==mode and d["checked_inputs"]==120 and d["replay"] and d["corrupt_rejected"],
               "Missing preflight checks")
        inputs[name] = dict(preflight=filehash(pin))
        if not controls:
            cert = audit(root,mode,True)
            ensure(cert==read(root/"assessment"/AUDIT/mode/"final.json"),"Changed extraction receipt")
            inputs[name]["closed"] = digest(cert)
        for sid,p in d["control_files"]["addresses"].items():
            address = {k:p[k] for k in ("bounds","chosen","passages","sha256")}
            ensure(chosen.setdefault(sid,address)==address,"Different exposure")
    names = ARMS[:2] if controls else ARMS
    records = {name:collect(root,name,chosen,True) for name in names}
    if not controls:
        prior = root/"assessment"/ID/"controls.json"
        if prior.exists():
            ensure(read(prior)["arms"]=={k:records[k] for k in ARMS[:2]}, "Control bodies changed")
        notes = records[TASK]["rows"]
        for sid,val in records[EXTRACT["task-extract"]]["rows"].items():
            ensure(val["brief"]==notes[sid]["brief"], "Different V44 task")
    result = dict(arms=records,inputs=inputs,addresses=digest(chosen),scopes={},
                  code=filehash(Path(__file__)),policy=filehash(Path(__file__).with_suffix(".md")),
                  helpers={f:filehash(Path(__file__).with_name(f+".py")) for f in
                           ("writing","independence","extract_audit","extract_cache","extract_anchor")})
    for lang in ("ALL","ru","en"):
        summary = result["scopes"][lang] = dict(arms={},paired={})
        for name,data in records.items():
            items = [v for v in data["rows"].values() if lang=="ALL" or v["lang"]==lang]
            s = summary["arms"][name] = describe(items)
            if s:
                print(lang,name,s["n"],s["repeat50"],s["longest"],
                      s["metrics"]["50"]["h"]["any"],"mean percent",
                      *[round(100*s["metrics"]["10"][k]["mean"],4)
                        for k in ("h","chosen","rest","brief","visible")],flush=True)
        for left,right in combinations(names,2):
            a,b = (records[n]["rows"] for n in (left,right))
            ids = sorted(i for i in a.keys() & b.keys() if lang=="ALL" or a[i]["lang"]==lang)
            ensure(all(a[i]["h"]==b[i]["h"] for i in ids),"Unpaired H")
            if ids:
                pair = summary["paired"][left+"->"+right] = dict(n=len(ids),ids=digest(ids))
                for field in ("h","chosen","rest","brief","visible"):
                    values = [[r[i]["spans"]["10"][field]/r[i]["spans"]["10"]["words"] for i in ids]
                              for r in (a,b)]
                    pair[field] = delta(*values)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--controls",action="store_true")
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    target = base/"assessment"/ID
    os.umask(0o077)
    with lock(target/".lock"):
        seal(target/("controls.json" if args.controls else "final.json"),compute(base,args.controls))
