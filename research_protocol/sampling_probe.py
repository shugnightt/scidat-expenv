"""Transmission check with neutral, short prompts. No corpus outputs or metric optimisation."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import threading
from collections import Counter

from generation.runner import Counters
from generation.transport import Redup
from generation.records import digest
from pipeline.io import filehash, lock, read
from pipeline.iteration import production_lock
from .purpose_reader import review, history
from .replication import FRESH, seal
from .assessment import ensure

STUDY = "sampling-probe-night-v1"
TASKS = (
    "Назови восемь существительных, которые можно встретить в тексте о наблюдении за облаками. Только слова.",
    "Give eight possible nouns for a paragraph about a library. Only the words.",
    "Напиши короткое первое предложение для эссе о разнообразии городских парков. Только предложение.",
    "Write one opening sentence about studying distant galaxies. Output only this sentence.",
    "Предложи одно короткое название для заметки об устройстве календарей. Только название.",
    "Suggest one short title for an essay about the history of ceramics. Only the title.",
)
OPTIONS = {"default":{}, "p85":{"top_p":.85}, "t70":{"temperature":.7}, "t115":{"temperature":1.15},
           "cold":{"temperature":.05}, "narrow":{"top_p":.05}}


def execute(root):
    import run
    run.ROOT = root/"release-validation"
    run.runtime_environment(True)
    cfg = read(root/"lab/runs"/FRESH/"result/conditions.json")["settings"]["generation"]
    ensure(cfg["concurrency"]==20 and cfg["top_p"] is cfg["temperature"] is None and
           cfg["article_reasoning_effort"]=="low" and cfg["seed"]==42, "Unexpected main config")
    base = dict(model=cfg["model"],stream=True,stream_options=dict(include_usage=True),
                reasoning_effort="low",chat_template_kwargs=dict(thinking=True),max_completion_tokens=2048)
    folder = root/"checks"/STUDY
    cases = {}
    for i,prompt in enumerate(TASKS):
        for mode, change in dict(OPTIONS, repeated={}).items():
            for seed in ((42,) if mode=="repeated" else (42,1729)):
                key = f"{mode}-{seed}-{i}"
                cases[key] = dict(base,**change,seed=seed,messages=[dict(role="user",content=prompt)])
    seal(folder/"plan.json",dict(code=filehash(Path(__file__)),cases=cases,config=digest(cfg)))
    api = Redup(cfg, os.environ.get("LLM_API_KEY"))
    counters,stop = Counters(), threading.Event()
    with production_lock(), ThreadPoolExecutor(max_workers=20) as pool:
        futures = []
        for key in sorted(cases, key=lambda x:digest([STUDY,x])):
            futures.append(pool.submit(review,key,cases[key],folder/key,api,cfg,counters,stop))
        try:
            for n,f in enumerate(as_completed(futures),1):
                f.result()
                if n%10==0 or n==len(cases):
                    print(n,len(cases),counters.view(),flush=True)
        except BaseException:
            stop.set()
            raise
    ensure(counters.view()["peak_active_requests"]<=20 and not counters.view()["active_requests"],"Limit")
    records,errors,models={},Counter(),Counter()
    for key,payload in cases.items():
        rec = history(folder/key,digest(payload))[-1]
        answer = rec.get("response",{})
        meta = answer.get("meta",{})
        if meta.get("finish_reason")!="stop" or not answer.get("raw","").strip():
            errors[str(rec.get("error",{}).get("status",meta.get("finish_reason")))]+=1
            continue
        models[meta.get("model") or "unknown"]+=1
        records[key] = digest(" ".join(answer["raw"].split()))
    print("counts",len(records),dict(errors),dict(models),flush=True)
    contrasts = {}
    for mode in (*OPTIONS,"repeated"):
        pairs = [(k, "default-"+k.split("-",1)[1]) for k in records if k.startswith(mode+"-")]
        paired = [(k,b) for k,b in pairs if b in records]
        seeds = [(f"{mode}-42-{i}",f"{mode}-1729-{i}") for i in range(len(TASKS))]
        available = [(x,y) for x,y in seeds if x in records and y in records]
        item = dict(ok=len(pairs),matched=len(paired),equal_default=sum(records[k]==records[b] for k,b in paired),
                    seed_pairs=len(available),equal_seed=sum(records[x]==records[y] for x,y in available))
        contrasts[mode]=item
        print(mode,item,flush=True)
    seal(folder/"report.json", dict(plan=filehash(folder/"plan.json"),results=records,errors=dict(errors),
                                    models=dict(models),checks=contrasts))


if __name__=="__main__":
    os.umask(0o077)
    root=Path(sys.argv[1]).resolve(strict=True)
    with lock(root/"checks"/(STUDY+".lock")):
        execute(root)
