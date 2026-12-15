"""Verify every input path, request and eligible reply of V58/V59, including the control."""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
import statistics

from generation.originality import path_positions, words
from generation.protocol import source_inventory
from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from .edition_effects import delivery
from .prospective import outcome, screen
from .replenishment import AUDIT as OLD, audit as parent_audit
from .replication import seal, ensure
from .stage_trial import prior_bytes
from .workshop import ARMS, EXAMPLE, EXEMPLARS, PARENT, REFRESH, REVIEW, proposal, registered, valid_writer
from .writer_trial import history, expected_form
from .writing import coverage, stage_info

ID = "workshop-59-v1"


def counterpart(roles,examples):
    """Compute each within-block rank separately as a cross-check on the production zip."""
    def block(row):
        return row["lang"],row["quintile"],row["role"]
    def rank(row,tag):
        return digest(["reference-v1",tag,row["group"]])
    selected = {}
    for sid,row in roles.items():
        j = sum(block(r)==block(row) and rank(r,"task")<rank(row,"task") for r in roles.values())
        candidates = sorted((rank(r,"example"),k) for k,r in examples.items() if block(r)==block(row))
        selected[sid] = candidates[j][1]
    ensure(len(selected)==len(set(selected.values()))==240 and set(selected.values())==set(examples)
           and not set(roles)&set(examples) and not {x["h"] for x in roles.values()}&
           {x["h"] for x in examples.values()},"Not a disjoint bijection")
    return selected


def material(root,mode):
    roles,_,target = registered(root,REFRESH)
    proof = dict(route=mode,assignments={},targets=target)
    files = {}
    base = root/"lab/runs"/PARENT/"result"
    if mode==EXAMPLE:
        examples,docs,proof["exemplars"] = registered(root,EXEMPLARS)
        keys = counterpart(roles,examples)
    for sid,row in roles.items():
        record = dict(role=row,h=row["h"])
        if mode==EXAMPLE:
            ref = keys[sid]
            files[sid] = dict(example=docs[ref])
            record.update(reference=ref,sha=hexdigest(docs[ref].encode()))
            ensure(record["sha"]==examples[ref]["h"],"Different reference")
        else:
            brief,draft = (stage_info(base,sid,k)[1]["normalized"] for k in ("summary","article"))
            record.update(brief=hexdigest(brief.encode()),draft=hexdigest(draft.encode()))
            files[sid] = dict(brief=brief,draft=draft)
        proof["assignments"][sid] = record
    return proof,files


def expected(cfg,template,src,supplied,note=None):
    f = template[src["lang"]]
    request = expected_form(cfg,{src["lang"]:dict(f,text="{text}")},src,note)
    raw = f["text"].format(text=src["text"] if note is None else note,words=len(src["text"].split()),
                           **supplied)
    request["messages"][-1]["content"] = raw
    ensure((src["text"] in raw)==(note is None),"Human target exposed to author")
    return request


def verify_design(root,mode,sources,cfg,pair,render=False,preview=False):
    base = root/"lab/runs"/PARENT/"result"
    snap = read_record(base/"generation/snapshot.json")
    proof,files = material(root,mode)
    parent = parent_audit(root,"refresh-base",not preview)
    ensure(len(sources)==240 and len(parent["documents"])==240 and not snap["synthetic"]
           and all(d["reason"] is None for d in parent["documents"].values())
           and pair==proposal(mode) and valid_writer(proposal(EXAMPLE),snap["pair"])
           and cfg==snap["config"] and cfg["concurrency"]==20 and source_inventory(sources)==snap["sources"],
           "Incomplete or different control")
    if not preview:
        stored = read(root/"assessment"/OLD/PARENT/"final.json")
        for key in ("snapshot","cohort","documents","plan","attempts","archive"):
            ensure(parent[key]==stored[key],"Original audit drift")
        proof["parent"] = stored["archive"]
        with open_parent(root/"lab/exports"/(PARENT+".zip")) as p:
            ensure(p.lineage==proof["parent"] and p.run_id==PARENT and
                   all(filehash(base/f)==p.files[f]["sha256"] for f in p.files
                       if f.startswith(("generation/documents/","corpus/"))),"Changed parent files")
    invitations = {}
    for src in sources:
        sid = src["source_id"]
        origin,prior = stage_info(base,sid,"summary")
        task = prior["normalized"]
        first = expected(cfg,pair["summary"],src,files[sid])
        note = task if mode==EXAMPLE else "REPORT FOR PREFLIGHT ONLY"
        last = expected(cfg,pair["article"],src,files[sid],note)
        if mode==EXAMPLE:
            ensure(origin["payload"]==first and files[sid]["example"] in last["messages"][1]["content"],
                   "Different request or context")
        else:
            ensure(all(v in msg["messages"][1]["content"] for v in files[sid].values()
                       for msg in (first,last)),"Incomplete draft")
        if render:
            from generation.protocol import request
            ensure(request(cfg,pair["summary"],"summary",src)==first and
                   request(cfg,pair["article"],"article",src,note)==last,"Wrong wire message")
        invitations[sid] = [digest(first),digest(last)]
    return dict(control_files=dict(snapshot=digest(snap),cohort=parent["cohort"]),proof=digest(proof),
                invitations=invitations,reused=240 if mode==EXAMPLE else 0)


def scores(body,src,task,draft,report,example):
    g,h,s,d = map(words,(body,src,task,draft))
    stats = delivery(body,src)
    stats["words"] = len(g)
    for name,p in (("h",h),("task",s),("draft",d),("example",words(example)),("review",words(report))):
        if p:
            stats[name] = {str(k):coverage(g,p,k) for k in (8,10,20,50)}
    if report:
        stats["via_review"] = path_positions(h,words(report),g,10)
    def numbers(seq):
        return set(re.findall(r"\b\d{2,}\b"," ".join(seq)))
    risky = numbers(d)-numbers(s)-numbers(h)
    stats.update(unseen_before=len(risky),unseen_kept=len(risky&numbers(g)),
                 new_numbers=len(numbers(g)-numbers(s)-numbers(h)-numbers(d)),
                 changes=hexdigest(body.encode())!=hexdigest(draft.encode()))
    return stats


def audit(root,mode,archived):
    name = ARMS[mode]
    base = root/"lab/runs"/name/"result"
    parent = root/"lab/runs"/PARENT/"result"
    snap = read_record(base/"generation/snapshot.json")
    cfg,pair = snap["config"],snap["pair"]
    plan = read(root/"checks"/(name+"-preflight.json"))
    _,sources = sources_from(base/"input")
    design = verify_design(root,mode,sources,cfg,pair)
    proof,files = material(root,mode)
    saved = read(base/"provenance/workshop.json")
    ensure(all(plan[k]==v for k,v in design.items()) and not snap["synthetic"]
           and plan["checked_inputs"]==240 and plan["synthetic_attempts"]==8 and plan["mode"]==mode
           and plan["panel_sha256"]==filehash(base/"input/manifest.json")==filehash(parent/"input/manifest.json")
           and plan["pair"]==digest(pair)==snap["pair_sha256"] and digest(saved)==design["proof"]
           and all(saved[k]==v for k,v in proof.items()) and snap["sources"]==source_inventory(sources)
           and read(base/"conditions.json")["settings"]["generation"]==cfg,"Unregistered execution")
    if mode==EXAMPLE:
        prior_bytes(base,parent,PARENT)
    cohort = read(base/"cohort.json")
    ensure({hexdigest(s["source_id"].encode()) for s in sources}==
           {d.name for d in (base/"generation/documents").iterdir()},"Missing assignment")
    attempts,loss,results = Counter(),Counter(),{}
    for src,row in zip(sources,cohort,strict=True):
        sid = src["source_id"]
        ensure(row["source_id"]==sid and row["source_sha256"]==src["sha256"]
               and row["prompts_version"]==pair["id"] and row["lang"]==src["lang"]
               and row["duplicate_group"]==src["duplicate_group"], "Wrong source")
        first,task = stage_info(parent,sid,"summary")
        draft = stage_info(parent,sid,"article")[1]["normalized"]
        note,body = None,None
        item = dict(stages={},lang=src["lang"],quintile=src["quintile"])
        for stage in ("summary","article"):
            req,trials = history(base,snap,sid,stage)
            payload = expected(cfg,pair[stage],src,files[sid],note)
            ensure(req["payload"]==payload,"Unregistered payload")
            if stage=="summary" and mode==EXAMPLE:
                ensure(not trials and stage_info(base,sid,stage)==(first,task),"Different assignment")
                reply = task
            else:
                ensure(trials and all(t["error"]["retryable"] for t in trials[:-1]),"Missing attempt")
                attempts.update(stage+"."+t["state"] for t in trials)
                reply = trials[-1]["response"]
            text = reply["normalized"]
            ensure(text==" ".join(reply["raw"].split()) and reply["meta"]==row[stage+"_meta"],
                   "Modified response")
            item["stages"][stage] = dict(payload=digest(payload),history=digest(trials),reply=digest(reply))
            reason = outcome(stage,reply)
            if stage=="summary":
                note = text
                test = None if reason else screen(src["text"],note)
                ensure(row["summary_chars"]==len(note) and row["summary_screening"]==test,"Eligibility drift")
                reason = reason or test["reason"]
                if reason:
                    ensure(not (base/"generation/documents"/hexdigest(sid.encode())/"article").exists()
                           and not row["generated_chars"],"Ineligible writer")
                    break
            else:
                body = text
                ensure(row["generated_chars"]==len(body),"Length drift")
        ensure(row["reason"]==reason and row["status"]==("excluded" if reason else "ok"),"Admission drift")
        item["reason"] = reason
        if reason:
            ensure(row["article_sha256"] is None and row["article_path"] is None,"Excluded G")
            loss[reason]+=1
        else:
            delivered = base.joinpath(*safe_parts(row["article_path"])).read_bytes()
            ensure(delivered==body.encode() and hexdigest(delivered)==row["article_sha256"],"Stored G drift")
            item["scores"] = scores(body,src["text"],task["normalized"],draft,
                                    note if mode==REVIEW else "",files[sid].get("example",""))
        results[sid] = item
    result = dict(name=name,code=filehash(Path(__file__)),plan=digest(plan),snapshot=digest(snap),
                  cohort=filehash(base/"cohort.json"),rows=results,attempts=dict(attempts),lost=dict(loss))
    if archived:
        with open_parent(root/"lab/exports"/(name+".zip")) as p:
            ensure(p.run_id==name and not p.conditions["synthetic"] and
                   all(filehash(base/f)==p.files[f]["sha256"] for f in p.files
                       if f.startswith(("generation/","corpus/","provenance/")) or
                       f in ("cohort.json","conditions.json","input/manifest.json")),"Unlinked release")
            result["archive"] = p.lineage
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=ARMS)
    parser.add_argument("--archives",action="store_true")
    parser.add_argument("--preview",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    if args.preview:
        base = root/"lab/runs"/PARENT/"result"
        _,sources = sources_from(base/"input")
        cfg = read_record(base/"generation/snapshot.json")["config"]
        x = verify_design(root,args.mode,sources,cfg,proposal(args.mode),preview=True)
        print("preview only",args.mode,len(x["invitations"]),digest(x["invitations"]))
    else:
        dest = root/"assessment"/ID/ARMS[args.mode]
        with lock(dest/".lock"):
            data = audit(root,args.mode,args.archives)
            if args.archives and (dest/"preliminary.json").exists():
                ensure({k:v for k,v in data.items() if k!="archive"}==read(dest/"preliminary.json"),
                       "Different preliminary evidence")
            seal(dest/("final.json" if args.archives else "preliminary.json"),data)
            print(data["name"],data["attempts"],data["lost"],"archived",args.archives)
            for lang in ("ru","en"):
                d = [v["scores"] for v in data["rows"].values() if v["lang"]==lang and not v["reason"]]
                if d:
                    print(lang,len(d),statistics.median(s["length"] for s in d),
                          {key:sum(bool(s[key]) for s in d) for key in ("repeat50","changes","short")},
                          {k:sum(s[k]["10"]/s["words"] for s in d)/len(d)
                           for k in ("h","example","draft","review") if k in d[0]})
