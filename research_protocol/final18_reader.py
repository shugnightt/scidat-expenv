"""Content review of complete deliveries. No outcomes, corpus metrics or test labels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import threading
from generation.protocol import settings
from generation.records import digest, utc
from generation.runner import Counters
from generation.transport import Redup
from pipeline.io import filehash, hexdigest, lock, read, safe_parts, save
from pipeline.iteration import production_lock, sources_from
from . import final18_archive as audit
from . import final18_quality as q
from .final18_build import BLOCKS, DESIGN, PILOT
from .purpose_reader import history, review
from .replication import seal
from .assessment import ensure

ROOT=Path(os.environ.get("R","."))
HOME=Path(os.environ.get("F","."))
STUDY="final18-read-v1"
OUT=HOME/STUDY
PROMPT=Path(__file__).with_name("final18_reader.txt")
CODES=("ok","topic","function","language","chat","template","layout","seam","incomplete",
       "incoherent","copy","results","attribution","edit")
PARALLEL=20


def bodysha(text):
    return hexdigest(text.encode())


def arriving(folder,src,assignment):
    """Bind all writer journal entries, publication and commission, even before GPU work."""
    sid=src["source_id"]
    lang=src["lang"]
    ensure(lang==assignment["lang"] and src["sha256"]==assignment["source_sha256"]
           ==bodysha(src["text"]) and assignment["source_id"]==sid,"Wrong source")
    recent={}
    journal=audit.journals(folder,src)
    for j in journal:
        if j["state"]!="succeeded":
            continue
        r=j["response"]
        ensure(j["stage"] not in recent and r["meta"]["finish_reason"]=="stop" and
               r["raw"].strip() and r["normalized"].strip(),"Invalid accepted stage")
        recent[j["stage"]]=r
    if assignment["status"]!="ok":
        ensure(assignment["status"]=="excluded" and assignment["reason"] and "article" not in recent,
               "Unexpected generation loss")
        return None
    ensure(set(recent)==({"summary","opening","article"} if lang=="ru" else {"summary","article"}),
           "Missing accepted stage")
    article=recent["article"]
    g=folder.joinpath(*safe_parts(assignment["article_path"])).read_bytes().decode("utf-8")
    ensure(assignment["article_sha256"]==bodysha(g),"Changed article")
    data=dict(language=lang,SOURCE=src["text"],COMMISSION=recent["summary"]["raw"])
    if lang=="ru":
        a=recent["opening"]["normalized"]
        b=article["normalized"]
        ensure(g==a+" "+b and q.reason_ru("article",article,src,None,a) is None,
               "Assembly mismatch")
        data.update(seam_unicode_offset=len(a),last_and_first=a[-120:]+" || "+b[:120])
    else:
        raw=article["raw"]
        changes=q.edits(raw)
        ensure(q.reason_en("article",article,src,None) is None and q.render_en(article)==g
               and q.render_en({"raw":g})==g and q.unmark(raw,changes)==g
               and q._WORD.findall(raw)==q._WORD.findall(g),"English render drift")
        data.update(RAW=raw,removed_ranges=[list(v) for v in changes])
    data["PUBLISHED"]=g
    return data


def qualification(data):
    h,g=data["SOURCE"],data["PUBLISHED"]
    match=audit.similarity(h,g)
    s=audit.summary(g)
    flags=[k for k in ("chat","slot","mark","repeat25") if s[k]]
    if match["contiguous"]>=10:
        flags.append("copy10")
    return dict(flags=flags,compare=match,h=bodysha(h),g=bodysha(g),lang=data["language"],
                content=digest(data),edits=Counter(c[2] for c in data.get("removed_ranges",[])))


def inputs(name):
    path=ROOT/"lab/runs"/name/"result"
    files=("input/manifest.json","cohort.json","conditions.json","generation/snapshot.json")
    hashes={k:filehash(path/k) for k in files}
    ensure(not read(path/"conditions.json")["synthetic"],"Synthetic source")
    if name!=PILOT:
        plan=read(ROOT/"checks"/(DESIGN+".json"))
        ensure(hashes["input/manifest.json"]==plan["manifests"][name],"Different input")
    _,docs=sources_from(path/"input")
    rows=read(path/"cohort.json")
    byid={r["source_id"]:r for r in rows}
    ensure(len(byid)==len(rows)==len(docs)==(4 if name==PILOT else 100),"Incomplete assignment")
    data,records={},{}
    for src in docs:
        sid=src["source_id"]
        item=arriving(path,src,byid.pop(sid))
        if item is not None:
            data[sid]=item
            records[sid]=qualification(item)
    for lang in ("ru","en"):
        ids=sorted((sid for sid,v in records.items() if v["lang"]==lang),
                   key=lambda sid: digest([STUDY,"sample",name,sid]))
        for i,sid in enumerate(ids):
            records[sid]["random_control"]=i*10<len(ids)
    return hashes,records,data


def config():
    cfg=settings(dict(timeout_seconds=60,retry_max_seconds=60,max_attempts=6))
    ensure(cfg["concurrency"]==PARALLEL and cfg["seed"]==42 and cfg["retry_initial_seconds"]==2,
           "Reader configuration drift")
    wire=dict(model=cfg["model"],stream=True,stream_options=dict(include_usage=True),
              reasoning_effort="low",chat_template_kwargs=dict(thinking=True),seed=42,
              max_completion_tokens=8192)
    return cfg,wire


def request(wire,data,round_no):
    order=list(data)
    if round_no==2:
        order.reverse()
    if round_no==3:
        order=["PUBLISHED","SOURCE","COMMISSION"]+[k for k in order if k not in ("PUBLISHED","SOURCE","COMMISSION")]
    content=json.dumps({k:data[k] for k in order},ensure_ascii=False)
    ensure(json.loads(content)==data,"Review truncation")
    instruction=PROMPT.read_text(encoding="utf-8")
    return dict(wire,messages=[dict(role="system",content=instruction),dict(role="user",content=content)])


def keyname(name,sid,round_no):
    return digest([STUDY,name,sid,round_no])


def one_json(pairs):
    ensure(len(dict(pairs))==len(pairs),"Duplicate review fields")
    return dict(pairs)


def parse(response,data):
    if response["meta"]["finish_reason"]!="stop":
        return {"verdict":"invalid","issue":"finish"}
    text=response["raw"].strip()
    if text.startswith(chr(96)*3) and text.endswith(chr(96)*3):
        text=re.sub("^"+chr(96)*3+r"(?:json)?\s*","",text[:-3],flags=re.I).strip()
    try:
        v=json.loads(text,object_pairs_hook=one_json)
        ensure(v["verdict"] in ("pass","check","reject") and v["code"] in CODES,"Review schema")
        ensure(isinstance(v["checks"],list) and len(v["checks"])==6,"Review schema")
        ensure(all(w in ("ok","check","fail") for w in v["checks"]),"Review schema")
        ensure(all(isinstance(v[k],str) for k in ("quote","basis","reason")) and v["reason"].strip(),"Review schema")
    except (ValueError,TypeError,KeyError):
        return {"verdict":"invalid","issue":"schema"}
    if v["verdict"]=="pass":
        if v["code"]!="ok" or set(v["checks"])!={"ok"} or v["quote"].strip():
            return {"verdict":"invalid","issue":"inconsistent"}
    else:
        quote=q.fold(v["quote"])
        if v["code"]=="ok" or not 5<=len(quote)<=300 or quote not in q.fold(data["PUBLISHED"]):
            return {"verdict":"invalid","issue":"unverified_quote"}
        v["location"]=q.fold(data["PUBLISHED"]).index(quote)
        if v["basis"].strip() and q.fold(v["basis"]) not in q.fold(data["SOURCE"]):
            v["unverified_basis"]=True
    return v


def decide(reports,record):
    """Do not decide a hard case by majority vote. Preserve all reasons."""
    if not reports:
        return "ask"
    if len(reports)==1:
        if record["flags"] or record["random_control"] or reports[0]["verdict"]!="pass":
            return "ask"
        return "pass"
    valid=[r for r in reports if r["verdict"]!="invalid"]
    if len(valid)<2:
        return "ask" if len(reports)<3 else "hold"
    if all(r["verdict"]=="pass" for r in valid):
        return "pass"
    if all(r["verdict"]=="reject" and not r.get("unverified_basis") for r in valid):
        if len(set(r["code"] for r in valid))==1 and max(r["location"] for r in valid)-min(
                r["location"] for r in valid)<=300:
            return "reject"
    return "ask" if len(reports)<3 else "hold"


def gather(name,sid,data,record,wire):
    reports=[]
    costs=[]
    for i in range(1,4):
        choice=decide(reports,record)
        if choice!="ask":
            break
        key=keyname(name,sid,i)
        payload=request(wire,data,i)
        path=OUT/name/"answers"/key
        history_rows=history(path,digest(payload))
        if not history_rows:
            return reports,costs,"ask",(key,payload,path)
        for t in history_rows:
            use=t.get("response",{}).get("meta",{}).get("usage") or {}
            costs.append(dict(key=key,n=t["n"],state=t["state"],start=t["start"],end=t.get("end"),
                              prompt=use.get("prompt_tokens"),completion=use.get("completion_tokens")))
        trial=history_rows[-1]
        if trial["state"]!="received":
            return reports,costs,"transport",None
        v=parse(trial["response"],data)
        reports.append(dict(v,key=key,round=i,trial=digest(trial)))
    return reports,costs,decide(reports,record),None


def prepare(name,cfg,wire):
    hashes,records,data=inputs(name)
    plan=dict(study=STUDY,block=name,hashes=hashes,records=records,wire=wire,
              configuration=digest(cfg),template=filehash(PROMPT),
              implementation=filehash(Path(__file__)),protocol=filehash(Path(__file__).with_name("final18.md")),
              policy=filehash(Path(q.__file__)),max_seconds=7200,parallel=PARALLEL)
    target=OUT/name
    target.mkdir(exist_ok=True,parents=True)
    seal(target/"plan.json",plan)
    return data,records


def scan(blocks,wire,stage):
    tasks=[]
    for name,(data,records) in blocks.items():
        decisions,counts={},Counter()
        for sid,d in data.items():
            rr,cost,decision,task=gather(name,sid,d,records[sid],wire)
            if task:
                tasks.append(task)
            counts[d["language"]+"/"+decision]+=1
            decisions[sid]=dict(status=decision,readings=rr,cost=cost)
        target=OUT/name
        info=dict(plan=filehash(target/"plan.json"),decisions=decisions,counts=counts)
        save(target/"progress.json",info)
        if all(v["status"] in ("pass","reject","hold") for v in decisions.values()):
            seal(target/"readings.json",info)
        print(name,stage,dict(counts),flush=True)
    return sorted(tasks,key=lambda v:v[0])


def send(tasks,cfg,api,counters):
    stop=threading.Event()
    s=Counter()
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        futures=[pool.submit(review,k,p,path,api,cfg,counters,stop) for k,p,path in tasks]
        try:
            for n,f in enumerate(as_completed(futures),1):
                s[f.result()]+=1
                if n%25==0 or n==len(tasks):
                    print(utc(),n,len(tasks),dict(s),counters.view(),flush=True)
        except BaseException:
            stop.set()
            raise
    totals=counters.view()
    ensure(totals["peak_active_requests"]<=PARALLEL and totals["peak_open_streams"]<=PARALLEL
           and not totals["active_requests"] and not totals["open_streams"],"Reader concurrency")
    ensure(s=={"received":len(tasks)},"Review transport not complete")


def run(names,allow):
    ensure(names and len(set(names))==len(names),"Duplicate or empty request")
    OUT.mkdir(exist_ok=True,parents=True)
    cfg,wire=config()
    with lock(OUT/"review.lock"):
        blocks={name:prepare(name,cfg,wire) for name in names}
        todo=scan(blocks,wire,0)
        if allow and todo:
            import run
            run.ROOT=ROOT/"release-validation"
            run.runtime_environment(True)
            api=Redup(cfg,os.environ.get("LLM_API_KEY"))
            counters=Counters()
            with production_lock():
                for step in (1,2,3):
                    if not todo:
                        break
                    send(todo,cfg,api,counters)
                    todo=scan(blocks,wire,step)
                ensure(not todo,"Unresolved review tasks")
                save(OUT/("session-"+digest([utc(),names])[:20]+".json"),
                     dict(finished=utc(),blocks=names,counters=counters.view()))
        if allow:
            ensure(all((OUT/name/"readings.json").exists() for name in names),"Pending or unknown transport outcome")


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--first",type=int,default=1)
    cli.add_argument("--last",type=int,default=1)
    cli.add_argument("--send",action="store_true")
    args=cli.parse_args()
    ensure(1<=args.first<=args.last<=len(BLOCKS),"Invalid review blocks")
    run([PILOT] if args.pilot else BLOCKS[args.first-1:args.last],args.send)


if __name__=="__main__":
    main()
