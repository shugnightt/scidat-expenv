"""Blinded purpose assessment on existing pairs. Never writes to a generating run."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import threading

from generation.limits import retry_delay
from generation.protocol import settings
from generation.records import digest, read_record, write_record, utc
from generation.runner import Counters
from generation.transport import consume, Redup, RequestFailure
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import production_lock
from pipeline.segment_source import open_parent
from .panel import ensure
from .replication import REFERENCE, PILOT, CONTROL, FRESH, seal
from .writing import stage_info

RUNS = dict(development=(REFERENCE,"iter034b-commission60-v1",PILOT,
                         "iter037a-plain-max60-v1","iter035b-plain-rewrite60-v1"),
            replication=(CONTROL,FRESH),
            evidence=("iter039-evidence60-v1",))
STUDY = "purpose-blind-v1"
SCHEMA = Path(__file__).with_name("purpose.json")
PARALLEL = 20


def plan_order(rows, panel):
    cells = defaultdict(list)
    for doc in rows:
        ensure(doc["is_test"] is False,"Reserved source")
        cells[doc["lang"],doc["quintile"]].append(doc["source_id"])
    n = 3 if panel=="replication" else 1
    ensure(len(cells)==10 and len(rows)==(60 if n==1 else 260),"Incorrect study panel")
    reverse,repeat = set(),set()
    for ids in cells.values():
        ensure(len(ids)%2==0,"Uneven cell")
        reverse.update(sorted(ids,key=lambda i:digest([STUDY,"order",i]))[::2])
        repeat.update(sorted(ids,key=lambda i:digest([STUDY,"replicate",i]))[:n])
    ensure(len(reverse)*2==len(rows) and len(repeat)==10*n,"Unbalanced order or repeat")
    return reverse,repeat


def build(root,panel,verify=False):
    data, inputs, lineage = {}, {}, {}
    docs, hashes = {}, {}
    runs = RUNS[panel]
    for name in runs:
        result = root/"lab/runs"/name/"result"
        manifest = read(result/"input/manifest.json")
        source = manifest["documents"]
        cohort = read(result/"cohort.json")
        ensure(not read(result/"conditions.json")["synthetic"],"Synthetic input")
        if not docs:
            docs = {d["source_id"]:d for d in source}
            reverse,repeat = plan_order(source,panel)
            original = manifest
        ensure(manifest==original and len(docs)==len(cohort) and
               set(docs)=={r["source_id"] for r in cohort},"Unpaired inputs")
        hashes[name] = {k:filehash(result/k) for k in ("input/manifest.json","cohort.json","conditions.json",
                                                       "generation/snapshot.json")}
        if verify:
            with open_parent(root/"lab/exports"/(name+".zip")) as parent:
                ensure(parent.run_id==name and all(parent.files[k]["sha256"]==v for k,v in hashes[name].items()),
                       "Different parent release")
                lineage[name]=parent.lineage
        for row in cohort:
            sid = row["source_id"]
            doc = docs[sid]
            ensure(doc["sha256"]==row["source_sha256"] and doc["lang"]==row["lang"],"Source mismatch")
            if row["status"]!="ok":
                ensure(row["status"]=="excluded" and row["reason"],"Unknown status")
                continue
            h,g = [result.joinpath(*safe_parts(row[key+"_path"])).read_bytes().decode()
                   for key in ("source","article")]
            ensure(hexdigest(h.encode())==doc["sha256"] and hexdigest(g.encode())==row["article_sha256"] and
                   row["article_meta"]["finish_reason"]=="stop","Incomplete or changed pair")
            req,resp = stage_info(result,sid,"article")
            ensure(resp["normalized"]==g and resp["meta"]==row["article_meta"],"Last answer mismatch")
            for second in ([False,True] if sid in repeat else [False]):
                key = digest([STUDY,panel,name,sid,second])
                flip = (sid in reverse) != second
                data[key]=dict(run=name,sid=sid,lang=doc["lang"],quintile=doc["quintile"],repeat=second,
                               h=doc["sha256"],g=row["article_sha256"],flip=flip,writer=digest(req["payload"]))
                inputs[key]=(g,h) if flip else (h,g)
    cfg = settings({})
    ensure(cfg["concurrency"]==PARALLEL and cfg["seed"]==42, "Unexpected service config")
    reader = dict(model=cfg["model"],stream=True,stream_options=dict(include_usage=True),reasoning_effort="low",
                  chat_template_kwargs=dict(thinking=True),seed=42,max_completion_tokens=65536)
    info = dict(id=STUDY,panel=panel,template=filehash(SCHEMA),runs=list(runs),
                assigned={k:{field:v[field] for field in ("lang","quintile","sha256")} for k,v in docs.items()},
                hashes=hashes,records=data,reader=reader,provider_profile=digest(cfg),
                concurrency=PARALLEL,deadline=7200,code=filehash(Path(__file__)))
    dest = root/"reviews"/STUDY/panel
    seal(dest/"plan.json",info)
    if verify:
        seal(dest/"archives.json",dict(plan=filehash(dest/"plan.json"),lineage=lineage))
    return dest,info,inputs,cfg


def request(reader, template, language, texts):
    spec = template[language]+"\n"+json.dumps(template["schema"],ensure_ascii=False)
    prompt = json.dumps(dict(A=texts[0],B=texts[1]),ensure_ascii=False)
    return dict(reader,messages=[dict(role="system",content=spec),dict(role="user",content=prompt)])


def history(folder,signature):
    trials = []
    for i,f in enumerate(sorted(folder.glob("attempt-*.json")),1):
        a = read_record(f)
        ensure(a["request"]==signature and a["n"]==i and a["state"] in ("sent","failed","received") and
               (not trials or trials[-1]["state"]=="failed"),"Invalid or duplicate review")
        trials.append(a)
    return trials


def review(key,payload,folder,api,cfg,counters,stop):
    signature = digest(payload)
    trials = history(folder,signature)
    if trials and (trials[-1]["state"]!="failed" or not trials[-1]["error"]["retryable"]):
        return trials[-1]["state"]
    for n in range(len(trials)+1,cfg["max_attempts"]+1):
        if stop.is_set():
            return "interrupted"
        item = dict(request=signature, key=key, n=n, state="sent", start=utc())
        f = folder/f"attempt-{n:03}.json"
        write_record(f,item)
        try:
            answer = consume(api,payload,{},"review",counters,stop,7200)
        except RequestFailure as exc:
            err=exc.info
            item.update(end=utc(),state="failed",error=err)
            write_record(f,item)
            if not err["retryable"] or n==cfg["max_attempts"]:
                return "failed"
            delay = retry_delay(cfg,n,err.get("retry_after_seconds"))
            if delay is None:
                stop.set()
                raise RuntimeError("Server Retry-After exceeds 60 s. Review paused.") from None
            stop.wait(delay)
            continue
        item.update(end=utc(),state="received",response=answer)
        write_record(f,item)
        return "received"
    return "failed"


def execute(root,panel,send):
    dest,info,pairs,cfg = build(root,panel)
    template = read(SCHEMA)
    keys = sorted(pairs)
    print("prepared",panel,Counter((m["lang"],m["repeat"]) for m in info["records"].values()),
          filehash(dest/"plan.json"),flush=True)
    for k in keys:
        d=info["records"][k]
        body=request(info["reader"],template,d["lang"],pairs[k])
        a,b=pairs[k]
        ensure(json.loads(body["messages"][-1]["content"])=={"A":a,"B":b},"Truncated inputs")
        history(dest/"answers"/k,digest(body))
    if not send:
        return
    import run
    run.ROOT=root/"release-validation"
    run.runtime_environment(True)
    api=Redup(cfg,os.environ.get("LLM_API_KEY"))
    counters,stop= Counters(),threading.Event()
    status=Counter()
    with production_lock(),ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        futures=[]
        for k in keys:
            body=request(info["reader"],template,info["records"][k]["lang"],pairs[k])
            futures.append(pool.submit(review,k,body,dest/"answers"/k,api,cfg,counters,stop))
        try:
            for n,f in enumerate(as_completed(futures),1):
                status[f.result()]+=1
                if n%25==0 or n==len(keys):
                    print(utc(),panel,n,len(keys),dict(status),counters.view(),flush=True)
        except BaseException:
            stop.set()
            raise
    ensure(counters.view()["peak_active_requests"]<=PARALLEL and not counters.view()["active_requests"],
           "Reader concurrency")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("panel",choices=tuple(RUNS))
    parser.add_argument("--read",action="store_true")
    args=parser.parse_args()
    base=args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base/"checks"/(STUDY+"-"+args.panel+".lock")):
        execute(base,args.panel,args.read)
