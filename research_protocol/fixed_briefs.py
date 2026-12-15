"""Audit writer-only sampling conditional on all V42 original requests and briefs."""
import argparse
from collections import Counter
import os
from pathlib import Path

from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from .assignment import FIXED, MODULE, PARENT, valid_writer
from .prospective import audit as original, AUDIT, outcome
from .replication import seal, ensure
from .writer_trial import history, expected_form
from .writing import stage_info

ID = "fixed-briefs-48-v1"


def compare_writer(mode, lang, note, old, new):
    """Check that the only changes on the wire are the preregistered edits."""
    _,hint,link = FIXED[mode]
    first,second = old["messages"]
    suffix = read(MODULE/"delivery.json")[lang]
    ensure(first["role"]=="system" and second["role"]=="user" and
           second["content"].startswith(note+"\n\n") and second["content"].endswith("\n\n"+suffix),
           "Original assignment missing")
    if link:
        first = dict(first,content=first["content"]+"\n\n"+read(MODULE/"continuity.json")[lang])
    if not hint:
        second = dict(second,content=note+"\n\n"+suffix)
    ensure(dict(old,messages=[first,second])==new and (new==old)==(hint and not link),
           "Unexpected wire change")


def verify_parent(root,mode,sources,pair,cfg):
    from generation.protocol import request
    base = root/"lab/runs"/PARENT/"result"
    cert = original(root,"discovery-base",True)
    ensure(cert==read(root/"assessment"/AUDIT/PARENT/"final.json"),"Unverified V42")
    prior = read_record(base/"generation/snapshot.json")
    rows = {r["source_id"]:r for r in read(base/"cohort.json")}
    ensure(cfg==prior["config"] and valid_writer(pair,prior["pair"]) and pair["writer_condition"]==mode
           and len(rows)==len(sources)==120 and {s["source_id"] for s in sources}==set(rows),
           "Wrong roster, messages or config")
    invitations = {}
    for d in sources:
        sid = d["source_id"]
        row = rows[sid]
        ensure(row["status"]=="ok" and row["source_sha256"]==d["sha256"] and row["lang"]==d["lang"]
               and row["duplicate_group"]==d["duplicate_group"], "Wrong source or prior attrition")
        req,note = stage_info(base,sid,"summary")
        prev,_ = stage_info(base,sid,"article")
        current = request(cfg,pair["article"],"article",d,note["normalized"])
        ensure(req["payload"]==request(cfg,pair["summary"],"summary",d)
               and current==expected_form(cfg,pair["article"],d,note["normalized"]),
               "Render changed")
        compare_writer(mode,d["lang"],note["normalized"],prev["payload"],current)
        invitations[sid] = digest(current)
    return dict(reused=120,invitations=invitations,control_files=dict(parent=digest(cert)))


def audit(root,mode,archived):
    name = FIXED[mode][0]
    parent = root/"lab/runs"/PARENT/"result"
    here = root/"lab/runs"/name/"result"
    plan = read(root/"checks"/(name+"-preflight.json"))
    cert = original(root,"discovery-base",True)
    snap = read_record(here/"generation/snapshot.json")
    old = read_record(parent/"generation/snapshot.json")
    cfg,pair = snap["config"],snap["pair"]
    _,sources = sources_from(here/"input")
    rows = read(here/"cohort.json")
    prior = {d["source_id"]:d for d in read(parent/"cohort.json")}
    ensure(cert==read(root/"assessment"/AUDIT/PARENT/"final.json")
           and digest(cert)==plan["control_files"]["parent"] and len(sources)==len(rows)==len(prior)==120
           and plan["panel_sha256"]==filehash(here/"input/manifest.json")==filehash(parent/"input/manifest.json")
           and plan["pair"]==digest(pair)==snap["pair_sha256"] and pair["writer_condition"]==mode
           and valid_writer(pair,old["pair"]) and snap["synthetic"] is False
           and cfg==old["config"]==read(here/"conditions.json")["settings"]["generation"]
           and snap["sources"]==old["sources"] and plan["mode"]==mode and set(prior)==set(plan["invitations"]),
           "Request or panel drift")
    received = here/"provenance"/PARENT
    ensure(filehash(received/"generation/snapshot.json")==filehash(parent/"generation/snapshot.json"),
           "Parent snapshot changed")
    old_paths = {str(f.relative_to(parent)):filehash(f)
                 for f in (parent/"generation/documents").glob("*/summary/*.json")}
    copied = {str(f.relative_to(received)):filehash(f)
              for f in (received/"generation/documents").glob("*/*/*.json")}
    ensure(copied==old_paths and not list((here/"generation/documents").glob("*/summary/attempt-*.json")),
           "Summary trials changed or another stage inherited")
    ensure({p.name for p in (here/"generation/documents").iterdir()}=={hexdigest(i.encode()) for i in prior},
           "Unknown document")
    answer,counts,loss,identical = {},Counter(),Counter(),0
    for src,row in zip(sources,rows,strict=True):
        sid = src["source_id"]
        control = prior[sid]
        ensure(sid==row["source_id"] and row["prompts_version"]==pair["id"]
               and all(row[k]==control[k] for k in ("lang","source_sha256","duplicate_group",
                       "summary_screening","summary_chars","summary_meta"))
               and hexdigest(here.joinpath(*safe_parts(row["source_path"])).read_bytes())==src["sha256"]
                   ==control["source_sha256"],"Pair or intermediate input changed")
        note_req,note_trials = history(here,snap,sid,"summary")
        first,note = stage_info(parent,sid,"summary")
        ensure(not note_trials and stage_info(here,sid,"summary")== (first,note) and
               first["payload"]==note_req["payload"]==expected_form(cfg,pair["summary"],src),
               "Brief inheritance")
        req,trials = history(here,snap,sid,"article")
        ensure(trials and all(t["error"]["retryable"] for t in trials[:-1]) and
               digest(req["payload"])==plan["invitations"][sid] and
               req["payload"]==expected_form(cfg,pair["article"],src,note["normalized"]),
               "Different invitation, non-retryable or missing response")
        prev = stage_info(parent,sid,"article")[0]["payload"]
        compare_writer(mode,row["lang"],note["normalized"],prev,req["payload"])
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
        answer[sid] = dict(trials=digest(trials),article=row["article_sha256"],summary=digest(note))
        counts.update(t["state"] for t in trials)
    data = dict(name=name,mode=mode,answers=answer,plan=digest(plan),parent=digest(cert),
                attempts=dict(counts),lost=dict(loss),identical=identical,cohort=filehash(here/"cohort.json"),
                snapshot=digest(snap),code={k:filehash(MODULE/k) for k in
                ("assignment.py","fixed_briefs.py","writer_trial.py")})
    if archived:
        with open_parent(root/"lab/exports"/(name+".zip")) as package:
            ensure(package.run_id==name and not package.conditions["synthetic"] and
                   all(filehash(here/f)==package.files[f]["sha256"] for f in
                       ("cohort.json","conditions.json","input/manifest.json","generation/snapshot.json")),
                   "Unlinked release")
            data["archive"]=package.lineage
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=tuple(FIXED))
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
