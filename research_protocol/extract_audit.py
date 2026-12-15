"""Reconstruct selected contexts and actual author messages using sealed controls."""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
import unicodedata

from generation.passages import archived_spans, select
from generation.protocol import source_inventory
from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from .assignment import MODULE, PARENT
from .extract_plan import TASK, EXTRACT, proposal, valid_writer
from .prospective import audit as original, AUDIT, outcome
from .replication import seal, ensure
from .writer_trial import history, expected_form
from .writing import stage_info

ID = "extracted-50-v1"


def reference(text, spans):
    """Slow check with integer comparisons, sentence sets and an explicit gap mask."""
    df = {}
    for j,(a,b) in enumerate(spans):
        for w in re.findall(r"[^\W\d_]+",unicodedata.normalize("NFKC",text[a:b]).casefold()):
            if len(w)>=4 and w.isalpha():
                df.setdefault(w,set()).add(j)
    links = [s for s in df.values() if 2<=len(s)<=max(2,len(spans)//5)]
    for width in (2,1):
        pool = []
        for j in range(len(spans)-width+1):
            a,b = spans[j][0],spans[j+width-1][1]
            used = set(range(j,j+width))
            terms = {k for k,s in enumerate(links) if used.intersection(s)}
            q = sum(2*(a+b)>=i*len(text) for i in (1,2,3))
            pool.append((a,b,q,terms,used,int(bool(re.search(r"\d\d",text[a:b])))))
        lengths = sorted(b-a for a,b,*_ in pool)
        if not lengths:
            continue
        middle = lengths[len(pool)//2]+lengths[(len(pool)-1)//2]
        accepted,features,quarters,masked = [],set(),set(),set()
        room = len(text)//4
        while True:
            best = None
            for point in pool:
                a,b,q,terms,used,bonus = point
                if b-a>room or masked.intersection(used):
                    continue
                new = q not in quarters
                num = (len(terms-features)+bonus+1)**2
                den = 2*(b-a)+middle
                if best is None or new>fresh or (new==fresh and num*d>p*den):
                    best,fresh,p,d = point,new,num,den
            if best is None:
                break
            a,b,q,terms,used,_ = best
            accepted.append([a,b])
            quarters.add(q)
            features.update(terms)
            masked.update(range(min(used)-1,max(used)+2))
            room -= b-a
        if accepted:
            return sorted(accepted)
    return []


def examine(root,mode,sources,pair,cfg,render=False):
    """Use only the original H spans, plus the V44 brief in the two-stage condition."""
    base = root/"lab/runs"/TASK/"result"
    cert = original(root,"discovery-task",True)
    ensure(cert==read(root/"assessment"/AUDIT/TASK/"final.json"),"Unverified V44")
    prior = read_record(base/"generation/snapshot.json")
    rows = {r["source_id"]:r for r in read(base/"cohort.json")}
    inherit = mode=="task-extract"
    ensure(cfg==prior["config"] and pair==proposal(mode) and (not inherit or valid_writer(pair,prior["pair"]))
           and len(rows)==len(sources)==120 and {s["source_id"] for s in sources}==set(rows)
           and prior["sources"]==source_inventory(sources), "Wrong writer or source population")
    invitations,addresses = {},{}
    with open_parent(root/"lab/exports"/(PARENT+".zip")) as anchor:
        ensure(anchor.run_id==PARENT and not anchor.conditions["synthetic"] and
               anchor.files["input/manifest.json"]["sha256"]==filehash(base/"input/manifest.json"),
               "Different H populations")
        for d in sources:
            sid,lang,text = d["source_id"],d["lang"],d["text"]
            row = rows[sid]
            ensure(row["status"]=="ok" and row["source_sha256"]==d["sha256"]==hexdigest(text.encode())
                   and row["lang"]==lang and row["duplicate_group"]==d["duplicate_group"],
                   "Source pairing or prior attrition")
            spans = archived_spans(anchor,text)
            loc = reference(text,spans)
            ensure(loc==select(text,spans) and sum(b-a for a,b in loc)<=len(text)//4,"Selection mismatch")
            form = pair["article"][lang]
            summary = None
            if inherit:
                req,note = stage_info(base,sid,"summary")
                ensure(req["payload"]==expected_form(cfg,pair["summary"],d),"First-stage payload")
                summary = note["normalized"]
            given = [text[a:b] for a,b in loc]
            segment = "\n\n---\n\n".join([form["heading"],*(given or [form["empty"]]),form["end"]])
            material = (summary if inherit else form["infer"])+"\n\n"+segment
            invitation = expected_form(cfg,pair["article"],d,material)
            if render:
                from generation.protocol import request
                ensure(invitation==request(cfg,pair["article"],"article",d,summary),
                       "Incorrect author request")
                if inherit:
                    ensure(req["payload"]==request(cfg,pair["summary"],"summary",d),
                           "Incorrect prior request")
            addresses[sid] = dict(bounds=digest(spans),chosen=loc,passages=digest(given),
                                  material=digest(material),sha256=row["source_sha256"])
            invitations[sid] = digest(invitation)
        control = dict(task=digest(cert),anchor=anchor.lineage,addresses=addresses)
    return dict(reused=120 if inherit else 0,invitations=invitations,control_files=control)


def verify_parent(root,mode,sources,pair,cfg):
    return examine(root,mode,sources,pair,cfg,render=True)


def audit(root,mode,archived):
    name = EXTRACT[mode]
    parent = root/"lab/runs"/TASK/"result"
    here = root/"lab/runs"/name/"result"
    plan = read(root/"checks"/(name+"-preflight.json"))
    snap = read_record(here/"generation/snapshot.json")
    cfg,pair = snap["config"],snap["pair"]
    _,sources = sources_from(here/"input")
    rows = read(here/"cohort.json")
    prior = {d["source_id"]:d for d in read(parent/"cohort.json")}
    pin = examine(root,mode,sources,pair,cfg)
    ensure(all(plan[k]==v for k,v in pin.items()) and len(sources)==len(rows)==len(prior)==120
           and plan["panel_sha256"]==filehash(here/"input/manifest.json")==filehash(parent/"input/manifest.json")
           and plan["pair"]==digest(pair)==snap["pair_sha256"] and snap["synthetic"] is False
           and cfg==read(here/"conditions.json")["settings"]["generation"]
           and snap["sources"]==source_inventory(sources) and plan["mode"]==mode, "Request drift")
    inherit = mode=="task-extract"
    received = here/"provenance"/TASK
    docs = here/"generation/documents"
    ensure({p.name for p in docs.iterdir()}=={hexdigest(i.encode()) for i in prior},"Unknown job")
    if inherit:
        ensure(filehash(received/"generation/snapshot.json")==filehash(parent/"generation/snapshot.json"),
               "Parent snapshot changed")
        old_paths = {str(f.relative_to(parent)):filehash(f)
                     for f in (parent/"generation/documents").glob("*/summary/*.json")}
        copied = {str(f.relative_to(received)):filehash(f)
                  for f in (received/"generation/documents").glob("*/*/*.json")}
        ensure(copied==old_paths and not list(docs.glob("*/summary/attempt-*.json")),
               "Summary trials changed or another stage inherited")
    else:
        ensure(not list(docs.glob("*/summary")) and not list((here/"provenance").glob("*/generation")),
               "Unexpected first-stage or inherited records")
    answer,counts,loss,identical = {},Counter(),Counter(),0
    for src,row in zip(sources,rows,strict=True):
        sid = src["source_id"]
        control = prior[sid]
        ensure(sid==row["source_id"] and row["prompts_version"]==pair["id"]
               and all(row[k]==control[k] for k in ("lang","source_sha256","duplicate_group"))
               and hexdigest(here.joinpath(*safe_parts(row["source_path"])).read_bytes())==src["sha256"]
                   ==control["source_sha256"],"Pair changed")
        if inherit:
            note_req,note_trials = history(here,snap,sid,"summary")
            first,note = stage_info(parent,sid,"summary")
            ensure(not note_trials and stage_info(here,sid,"summary")== (first,note) and
                   all(row[k]==control[k] for k in ("summary_screening","summary_chars","summary_meta"))
                   and first["payload"]==note_req["payload"]==expected_form(cfg,pair["summary"],src),
                   "Brief inheritance")
        else:
            ensure(row["summary_meta"] is None and row["summary_chars"]==0 and
                   stage_info(here,sid,"summary") is None, "Unexpected summary")
        req,trials = history(here,snap,sid,"article")
        ensure(trials and all(t["error"]["retryable"] for t in trials[:-1]) and
               digest(req["payload"])==plan["invitations"][sid], "Unexpected article trial")
        ans = trials[-1]["response"]
        normalized = " ".join(ans["raw"].split())
        why = outcome("article",ans)
        ensure(ans["normalized"]==normalized and ans["meta"]==row["article_meta"] and
               len(normalized)==row["generated_chars"] and row["reason"]==why and
               row["status"]==("excluded" if why else "ok"),"Outcome mismatch")
        if why:
            loss[why]+=1
            ensure(row["article_sha256"] is None and row["article_path"] is None,"Excluded body")
        else:
            body = here.joinpath(*safe_parts(row["article_path"])).read_bytes()
            ensure(body==normalized.encode() and hexdigest(body)==row["article_sha256"],"Article body")
            identical += row["article_sha256"]==control["article_sha256"]
        answer[sid] = dict(trials=digest(trials),article=row["article_sha256"],
                           summary=digest(note) if inherit else None)
        counts.update(t["state"] for t in trials)
    data = dict(name=name,mode=mode,answers=answer,plan=digest(plan),
                attempts=dict(counts),lost=dict(loss),identical=identical,cohort=filehash(here/"cohort.json"),
                snapshot=digest(snap),code={k:filehash(MODULE/k) for k in
                ("extract_plan.py","extract_audit.py","writer_trial.py","../generation/passages.py")})
    if archived:
        with open_parent(root/"lab/exports"/(name+".zip")) as package:
            ensure(package.run_id==name and not package.conditions["synthetic"] and
                   all(filehash(here/f)==package.files[f]["sha256"] for f in
                       ("cohort.json","conditions.json","input/manifest.json","generation/snapshot.json")),
                   "Unlinked release")
            for src in sources:
                sid = src["source_id"]
                if answer[sid]["article"] is not None:
                    ensure(digest(archived_spans(package,src["text"]))==
                           pin["control_files"]["addresses"][sid]["bounds"],"Boundary drift")
            data["archive"]=package.lineage
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=tuple(EXTRACT))
    parser.add_argument("--archives",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    target = root/"assessment"/ID/args.mode
    os.umask(0o077)
    with lock(target/".lock"):
        data = audit(root,args.mode,args.archives)
        if args.archives and (target/"preliminary.json").exists():
            ensure({k:v for k,v in data.items() if k!="archive"}==read(target/"preliminary.json"),
                   "Preliminary cohort changed")
        seal(target/("final.json" if args.archives else "preliminary.json"),data)
        print(data["name"],data["attempts"],data["lost"],data["identical"],"archived",args.archives)


if __name__=="__main__":
    main()
