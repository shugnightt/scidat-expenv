"""Independently replay V57's eligible tasks, ordered calls and complete deliveries."""
import argparse
from collections import Counter
import os
from pathlib import Path

from generation.protocol import source_inventory
from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from .prospective import AUDIT, audit as original, outcome
from .replication import seal, ensure
from .serial import NAME, MODE, PANEL, PARENT, valid_writer
from .stage_trial import prior_bytes
from .writer_trial import history, expected_form
from .writing import stage_info

ID = "serial-57-v1"


def second(cfg,pair,src,task,opening):
    last = pair["continuation"][src["lang"]]
    result = expected_form(cfg,pair["article"],src,task)
    result["messages"] = [dict(role="system",content=last["system"]),
                          dict(role="user",content=last["text"].format(text=task,prior=opening,
                                                   words=len(src["text"].split())))]
    return result


def verify_design(root,sources,cfg,pair,render=False):
    base = root/"lab/runs"/PARENT/"result"
    cert = original(root,"discovery-base",True)
    ensure(cert==read(root/"assessment"/AUDIT/PARENT/"final.json"),"Unverified original")
    origin = read_record(base/"generation/snapshot.json")
    rows = {r["source_id"]:r for r in read(base/"cohort.json")}
    ensure(cfg==origin["config"] and valid_writer(pair,origin["pair"]) and cfg["concurrency"]==20
           and cfg["seed"]==42 and len(rows)==len(sources)==120 and origin["sources"]==source_inventory(sources),
           "Control assignment or configuration drift")
    tasks = {}
    for src in sources:
        sid = src["source_id"]
        old = rows[sid]
        ensure(old["status"]=="ok" and old["source_sha256"]==src["sha256"]
               and old["lang"]==src["lang"] and old["duplicate_group"]==src["duplicate_group"],
               "Missing control or different source")
        first,reply = stage_info(base,sid,"summary")
        task = reply["normalized"]
        earlier = expected_form(cfg,pair["summary"],src)
        opening = expected_form(cfg,pair["article"],src,task)
        sample = "Open {text} with its own 50% marker.\nОбразец."
        last = second(cfg,pair,src,task,sample)
        ensure(earlier==first["payload"] and
               all(t["messages"][-1]["content"].startswith(task) and
                   t["messages"][-1]["content"].endswith(pair["delivery"][src["lang"]])
                   and src["text"] not in t["messages"][-1]["content"] for t in (opening,last)),
               "Unexpected writer material")
        if render:
            from generation.protocol import request
            ensure(earlier==request(cfg,pair["summary"],"summary",src) and
                   opening==request(cfg,pair["article"],"article",src,task) and
                   last==request(cfg,pair["continuation"],"article",src,(task,sample)),
                   "Changed rendering")
        tasks[sid] = digest(opening)
    return dict(invitations=tasks,control_files=dict(parent=digest(cert)),reused=len(tasks))


def reconstruct(cfg,pair,src,task,records):
    """First failed piece marks its delivery unavailable. Never trim a failed text to fit."""
    pieces,meta,why = [],[],None
    ensure(1<=len(records)<=2,"Wrong number of calls")
    for number,(req,reply) in enumerate(records):
        key = ("opening","article")[number]
        ensure(why is None,"Author called after a failed turn")
        if number==0:
            expected = expected_form(cfg,pair["article"],src,task)
        else:
            expected = second(cfg,pair,src,task,pieces[0])
        ensure(expected==req and src["text"] not in req["messages"][-1]["content"],
               "Different material or human article inserted")
        body = " ".join(reply["raw"].split())
        finish = reply["meta"]["finish_reason"]
        state = {"length":"incomplete","stop":"complete"}.get(finish,"unknown")
        ensure(body==reply["normalized"] and reply["meta"]["status"]==state and
               reply["meta"]["max_completion_tokens"]==65536,"Changed response")
        why = outcome(key,reply) or (None if body else key+"_empty")
        meta.append(dict(name=key,request=digest(req),response=digest(reply),meta=reply["meta"],chars=len(body)))
        pieces.append(body)
    ensure(why or len(pieces)==2,"Continuation lost")
    result = "" if why else " ".join(pieces)
    envelope = dict(assembly="two-turn-v1",parts=meta,status="excluded" if why else "complete",
                    finish_reason=finish,boundary=None if why else len(pieces[0]),
                    sha256=None if why else hexdigest(result.encode()))
    return why,result,envelope


def audit(root,archived):
    base = root/"lab/runs"/NAME/"result"
    parent = root/"lab/runs"/PARENT/"result"
    prior_bytes(base,parent,PARENT)
    snap = read_record(base/"generation/snapshot.json")
    cfg,pair = snap["config"],snap["pair"]
    _,sources = sources_from(base/"input")
    prereg = read(root/"checks"/(NAME+"-preflight.json"))
    design = verify_design(root,sources,cfg,pair)
    ensure(all(prereg[k]==v for k,v in design.items()) and not snap["synthetic"]
           and prereg["mode"]==MODE and prereg["checked_inputs"]==120 and prereg["synthetic_attempts"]==12
           and prereg["pair"]==digest(pair)==snap["pair_sha256"] and snap["sources"]==source_inventory(sources)
           and prereg["panel_sha256"]==filehash(base/"input/manifest.json")==filehash(parent/"input/manifest.json")
           and read(base/"conditions.json")["settings"]["generation"]==cfg,"Unregistered execution")
    rows = read(base/"cohort.json")
    old = {r["source_id"]:r for r in read(parent/"cohort.json")}
    docs = base/"generation/documents"
    ensure({f.name for f in docs.iterdir()}=={hexdigest(i.encode()) for i in old},"Unexpected job")
    answers,counts,loss = {},Counter(),Counter()
    for src,row in zip(sources,rows,strict=True):
        sid = src["source_id"]
        ensure(row["source_id"]==sid and row["prompts_version"]==pair["id"] and
               all(row[k]==old[sid][k] for k in ("source_sha256","duplicate_group","lang","summary_meta",
                                                  "summary_screening","summary_chars")),
               "Source, assignment or eligibility changed")
        req0,trials0 = history(base,snap,sid,"summary")
        prior = stage_info(parent,sid,"summary")
        ensure(not trials0 and stage_info(base,sid,"summary")==prior and req0["payload"]==prior[0]["payload"],
               "Assignment regenerated")
        folder = docs/hexdigest(sid.encode())
        stages = {f.name for f in folder.iterdir()}
        ensure(stages in ({"summary","opening"},{"summary","opening","article"}),"Turn inventory")
        records,receipts = [],[]
        for key in ("opening","article"):
            if key not in stages:
                break
            req,trials = history(base,snap,sid,key)
            ensure(trials and all(t["error"]["retryable"] for t in trials[:-1]),"Attempt chain")
            records.append((req["payload"],trials[-1]["response"]))
            receipts.append(digest(trials))
            counts.update(key+"."+t["state"] for t in trials)
        ensure(design["invitations"][sid]==digest(records[0][0]),"Unregistered initial request")
        why,body,envelope = reconstruct(cfg,pair,src,prior[1]["normalized"],records)
        ensure(row["article_meta"]==envelope and row["reason"]==why and row["generated_chars"]==len(body)
               and row["status"]==("excluded" if why else "ok"),"Incorrect assembly")
        if why:
            loss[why]+=1
            ensure(row["article_sha256"] is None and row["article_path"] is None,"Excluded body")
        else:
            saved = base.joinpath(*safe_parts(row["article_path"])).read_bytes()
            ensure(saved==body.encode() and row["article_sha256"]==envelope["sha256"],"Article body")
        answers[sid] = dict(trials=receipts,article=row["article_sha256"],boundary=envelope["boundary"])
    data = dict(name=NAME,mode=MODE,answers=answers,plan=digest(prereg),implementation=filehash(Path(__file__)),
                attempts=dict(counts),lost=dict(loss),cohort=filehash(base/"cohort.json"),snapshot=digest(snap))
    if archived:
        with open_parent(root/"lab/exports"/(NAME+".zip")) as package:
            ensure(package.run_id==NAME and not package.conditions["synthetic"] and
                   all(filehash(base/f)==package.files[f]["sha256"] for f in package.files
                       if f.startswith(("generation/","corpus/","provenance/")) or
                       f in ("cohort.json","conditions.json","input/manifest.json")),
                   "Unlinked release")
            data["archive"]=package.lineage
    return data


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--archives",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    target = root/"assessment"/ID
    os.umask(0o077)
    with lock(target/".lock"):
        data = audit(root,args.archives)
        if args.archives and (target/"preliminary.json").exists():
            ensure({k:v for k,v in data.items() if k!="archive"}==read(target/"preliminary.json"),
                   "Preliminary cohort changed")
        seal(target/("final.json" if args.archives else "preliminary.json"),data)
        print(data["name"],data["attempts"],data["lost"],"archived",args.archives)
