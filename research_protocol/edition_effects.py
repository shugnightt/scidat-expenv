"""On the identical assignment, test an edited article against BOTH observed drafts."""
import argparse
import os
from pathlib import Path
import re
import statistics

import numpy as np
from generation.originality import words, index
from generation.records import digest
from measurement.bootstrap import draws_for, REPEATS, BOOTSTRAP_SEED
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from .edition import NAME, PARENT, REPEAT
from .edition_audit import ID
from .delivery_check import scan
from .fixed_effects import KEYS, reductions
from .paired_grid import members
from .replication import ensure, seal
from .uncertainty import SCORES
from .writing import coverage, repeats, stage_info

ORDER = [PARENT,REPEAT,NAME]
STUDY = "grid56-v1"
REPORT = "synthesis-effects-56-v1"
EDITOR = re.compile(r"\b(drafts?|editorial (?:decision|revision)|the (?:first|second) version|"
                    r"черновик\w*|редакторск\w+ правк\w*|во втором варианте|в первом варианте)\b",re.I)


def compare(points,samples):
    ensure(points.shape==(3,len(KEYS)) and samples.ndim==3 and samples.shape[1:]==points.shape
           and np.isfinite(points).all() and np.isfinite(samples).all(),"Incomplete editorial design")
    full = np.concatenate((points[None],samples))
    ensure((full[:,:,:4]>=0).all() and np.allclose(full[:,:,1],abs(full[:,:,4]),rtol=0,atol=1e-14),
           "Wrong absolute magnitudes or column ordering")
    a,b,u = full.transpose(1,0,2)
    gains = np.minimum(a[:,:3],b[:,:3]) - u[:,:3]
    wins = (gains>0).all(axis=1)
    ensure(np.array_equal(wins,(u[:,:3]<a[:,:3]).all(axis=1)&(u[:,:3]<b[:,:3]).all(axis=1)),
           "Overlap drift")
    return dict(repeat=reductions(a-b),first=reductions(a-u),second=reductions(b-u),
                both_controls=dict(point=bool(wins[0]),joint=int(wins[1:].sum()),
                                   marginal=(gains[1:]>0).sum(axis=0).tolist(),
                                   and_w1=int((wins[1:] & (u[1:,3]<np.minimum(a[1:,3],b[1:,3]))).sum())))


def traced(x,y,k=10):
    blocks = index(x,k)
    hits = {p for j in range(len(y)-k+1) if y[j:j+k] in blocks for p in range(j,j+k)}
    ensure(len(hits)==coverage(y,x,k),"Trace calculation")
    return hits


def reuse(a,b,g):
    """Union counts a target position only once, regardless of competing source matches."""
    ta,tb = traced(a,g),traced(b,g)
    na,nb,ng = [set(re.findall(r"\b[0-9]{2,}\b"," ".join(w))) for w in (a,b,g)]
    return dict(size=len(g),first=len(ta),second=len(tb),both=len(ta&tb),either=len(ta|tb),
                from_first_50=coverage(g,a,50),from_second_50=coverage(g,b,50),
                same10=len(traced(a,b)),same10_base=len(b),
                common_numbers=len(na&nb),common_retained=len(na&nb&ng),
                unique_retained=len((na^nb)&ng),introduced=len(ng-(na|nb)))


def delivery(text,h):
    g = words(text)
    ensure(g,"Empty delivery")
    return dict(lexical_words=len(g),chars=len(text),length=len(text)/len(h),
                from_h=coverage(g,words(h),10)/len(g),repeat50=repeats(g,50),
                signals=scan(text),mentions=bool(EDITOR.search(text)),
                short=len(text)<=5000,sha=hexdigest(text.encode()))


def collect(root,final):
    base = {n:root/"lab/runs"/n/"result" for n in ORDER}
    cohort = {n:{r["source_id"]:r for r in read(b/"cohort.json")} for n,b in base.items()}
    roster = cohort[NAME]
    ensure(all(len(s)==120 and s.keys()==roster.keys() for s in cohort.values()),"Lost assignments")
    receipt = root/"assessment"/ID/("final.json" if final else "preliminary.json")
    proof = read(receipt)
    book = read(base[NAME]/"provenance/edition.json")
    pre = read(root/"checks"/(NAME+"-preflight.json"))
    ensure(proof["plan"]==digest(pre) and digest(book)==pre["editorial_proof"] and
           proof["cohort"]==filehash(base[NAME]/"cohort.json"), "Entry identity")
    records = {}
    for sid,c in roster.items():
        doc = base[NAME].joinpath(*safe_parts(c["source_path"])).read_bytes().decode("utf-8")
        item = book["orders"][sid]
        ensure(hexdigest(doc.encode())==item["source"]==c["source_sha256"]
               and item["lang"]==c["lang"],"Different parent")
        result = dict(first=item["first"],lang=item["lang"],failed=c["reason"],outputs={})
        proposals = []
        for n in ORDER:
            r = cohort[n][sid]
            ensure(r["source_sha256"]==item["source"] and
                   r["duplicate_group"]==item["group"],"Input mismatch")
            if r["status"]!="ok":
                ensure(n==NAME and bool(r["reason"]),"Missing earlier draft")
                continue
            text = base[n].joinpath(*safe_parts(r["article_path"])).read_bytes().decode("utf-8")
            profile = delivery(text,doc)
            token = proof["answers"][sid]["article"] if n==NAME else item["drafts"][n]
            ensure(profile["sha"]==r["article_sha256"]==token,"Different article")
            result["outputs"][n] = profile
            proposals.append(words(text))
        if c["status"]=="ok":
            a,b,u = proposals
            if result["first"]:
                a,b = b,a
            result["traces"] = reuse(a,b,u)
            note = stage_info(base[NAME],sid,"summary")[1]["normalized"]
            def numbers(s):
                return set(re.findall(r"\b[0-9]{2,}\b"," ".join(s)))
            both = numbers(a)&numbers(b)
            added = both-numbers(words(note))
            result["traces"].update(shared_outside_brief=len(added),also_in_final=len(added&numbers(u)),
                                    also_in_final_outside_h=len(added&numbers(u)-numbers(words(doc))))
        records[sid] = result
    return dict(inputs=filehash(receipt),rows=records,code=filehash(Path(__file__)))

def summarize(records,lang):
    subset = [v for v in records.values() if lang=="ALL" or v["lang"]==lang]
    profiles = {}
    for n in ORDER:
        rows = [v["outputs"][n] for v in subset if n in v["outputs"]]
        if rows:
            profiles[n] = dict(n=len(rows),median_length=statistics.median(r["length"] for r in rows),
                               mean_h=statistics.fmean(r["from_h"] for r in rows),
                               **{k:sum(bool(r[k]) for r in rows)
                                  for k in ("short","repeat50","signals","mentions")})
    t = [r["traces"] for r in subset if "traces" in r]
    stats = {}
    if t:
        stats = {k:statistics.fmean(d[k]/d["size"] for d in t)
                 for k in ("first","second","both","either")}
        stats.update(extra=statistics.fmean(d["same10"]/d["same10_base"] for d in t),
                     any50=sum(bool(d["from_first_50"] or d["from_second_50"]) for d in t),
                     both10=sum(bool(d["first"] and d["second"]) for d in t))
        stats.update({k:sum(d[k] for d in t) for k in ("common_numbers","common_retained","unique_retained",
                      "introduced","shared_outside_brief","also_in_final","also_in_final_outside_h")})
    return dict(assigned=len(subset),traced=len(t),arms=profiles,summary=stats)


def resolve(root,fmt,*,order=ORDER,report=REPORT,study=STUDY):
    """Reuse the paired, two-control test for a new treatment of the same V42/V48 tasks."""
    ensure(len(order)==len(set(order))==3 and order[:2]==[PARENT,REPEAT],"Unexpected controls")
    dest = root/"assessment/paired-grid"/study
    parents,spec = members(root, order)
    roster = read(dest/"roster.json")
    ensure(roster["names"]==order and all(roster[k]==v for k,v in spec.items()), "Roster drift")
    out = dict(roster=filehash(dest/"roster.json"), code=filehash(Path(__file__)),
               fmt=fmt, order=order, columns=list(KEYS), repeats=REPEATS, scopes={})
    for scope in ("ALL","ru","en"):
        folder = dest/fmt/scope.upper()
        doc = read(folder/"summary.json")
        chosen = [p for p in parents if scope=="ALL" or p["lang"]==scope]
        ensure(doc["names"]==order and doc["scope"]==scope.upper() and doc["fmt"]==fmt
               and doc["parents"]==[p["source_id"] for p in chosen]
               and doc["draws_sha256"]==filehash(folder/"draws.npz") and doc["repeats"]==REPEATS
               and doc["seed"]==BOOTSTRAP_SEED,"Expected a common stratified bootstrap")
        points = []
        for name in order:
            base = root/"assessment"/name/fmt
            ensure(read(base/"summary.json")["observations_sha256"]==doc["inputs"][name]
                   ==filehash(base/"observations.jsonl"),"Observation table drift")
            a = doc["arms"][name]
            m = a["native"]
            points.append([a["kl_tts"],abs(m["delta"]),m["kl_shuffle"],a["w1"],m["delta"]])
        result = dict(summary=filehash(folder/"summary.json"), n=len(chosen), points=points)
        with np.load(folder/"draws.npz",allow_pickle=False) as data:
            ensure(np.array_equal(draws_for(chosen,REPEATS,BOOTSTRAP_SEED),data["counts"]), "Different draws")
            arrays = {k: data[k] for k in data.files if k!="counts"}
            for grid in ("fixed","adaptive"):
                keys = [("adaptive_tts" if grid=="adaptive" and k=="kl_tts" else k) for k in KEYS]
                samples = np.stack([np.stack([arrays[f"{j}_{k}"] for k in keys],axis=1)
                                    for j in range(len(order))],axis=1)
                item = compare(np.array(points),samples)
                for name,k in zip(order[1:],("repeat","first"),strict=True):
                    prior = doc["changes"][PARENT+"->"+name][grid]
                    check = item[k]
                    ensure(check["joint"]==prior["joint"] and check["down"][:3]==prior["improves"]
                           and all(check["bands"][i]==prior["bands"][s] for i,s in enumerate(SCORES)),
                           "Original contrast did not reproduce")
                result[grid] = item
                print(fmt,scope,grid,len(chosen),item["both_controls"])
        out["scopes"][scope.upper()] = result
    seal(root/"assessment"/report/(fmt+".json"),out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("fmt",choices=("whole","segments","preliminary","final"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    dest = root/"assessment"/REPORT
    with lock(dest/".lock"):
        if args.fmt in ("preliminary","final"):
            result = collect(root,args.fmt=="final")
            result["scope"] = {lang:summarize(result["rows"],lang) for lang in ("ALL","ru","en")}
            if args.fmt=="final" and (dest/"preliminary.json").exists():
                ensure(result["rows"]==read(dest/"preliminary.json")["rows"],"Changed evidence")
            seal(dest/(args.fmt+".json"),result)
            for name,report in result["scope"].items():
                print(name,report)
        else:
            resolve(root,args.fmt)
