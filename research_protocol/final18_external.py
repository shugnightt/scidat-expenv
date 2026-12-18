"""Fixed native external pools. Validate old shards, then plan the minimal top-ups.

All private files remain on the host. This module never sends model requests
and never ranks documents by their observed values.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import traceback
from generation.records import digest
from pipeline.io import filehash, hexdigest, read, save, canonical
from research_reproduction.sampling import checked_manifest, stream_jsonl, native_records
from research_reproduction.benchmark import _observations
from .final18_protect import norm
from .supplementary_sources import records as supplemental
from .supplementary_measure import raw_rows, SPLITS, V10_SIGNATURE
from .assessment import ensure
from .replication import seal

SLUGS = ("outfox","semeval24-mono","gpt2","mage","iberautex","mgt1-mono","llmtrace-ru","llmtrace-en",
         "hc3","autex23-eng","ghostbuster","mgtbench","pan24","semeval24-multi","m4","mgt1-multi",
         "coffeebank","tweepfake")
SPLIT = {"test":0,"validation":1,"train":2,"unspecified":0,"bootstrap":2}
LABELS = ("human","machine")
TARGET = 500
SEEDS = (42,20261213)
ROOT = Path(os.environ.get("R","."))
HOME = Path(os.environ.get("F","."))
X = ROOT/"external"
Y = HOME/"sources"
SUP = X/"supplementary-17-v1"
SCHEMA = "final18-external-v1"
OUT = HOME/SCHEMA


def runtime():
    import run
    run.ROOT = ROOT/"release-validation"
    run.runtime_environment(False)


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    from measurement.encoders import ASSETS, model_directory
    path = model_directory(ASSETS["token"],offline=True,cache_dir=ROOT/"release-validation/.runtime/huggingface/hub")
    obj = AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    ensure(obj.is_fast,"Expected pinned fast tokenizer")
    return obj


def token_count(text):
    return len(tokenizer()(text,add_special_tokens=False,return_attention_mask=False,
                            truncation=False,verbose=False)["input_ids"])


def old_rows(slug):
    """Bind the saved initial order to the identity and the exact six old shards."""
    prior, proof = {},[]
    for base in (X/"runs",SUP/"runs"):
        for folder in sorted(base.glob("*/datasets/"+slug)):
            if not (folder/"manifest.json").is_file():
                continue
            manifest=checked_manifest(folder)
            run=folder.parents[1]
            seed=manifest["seed"]
            ensure(seed in SEEDS,"Unexpected sampling seed")
            group=SEEDS.index(seed)
            rec=dict(run=run.name,seed=seed,manifest=manifest["manifest_sha256"])
            if not (run/"measurement-status.json").is_file():
                if group==0:
                    continue
                docs=manifest["documents"]
                _observations(folder,manifest)
            else:
                status=read(run/"measurement-status.json")[slug]
                if not status.get("shards"):
                    continue
                _observations(folder,manifest)
                docs=raw_rows(folder,manifest,status)
                rec.update(shards=status["shards"])
            proof.append(rec)
            for d in docs:
                identity=(d["split"],str(d["id"]),d["label"],d["language"],d["text_sha256"])
                val=None
                if "shards" in rec:
                    val=dict(usable=all(d[k] is not None and math.isfinite(d[k]) for k in
                                        ("tts","perturbation","shuffle","phd","mle")),
                             source_id=d["source_id"],method=V10_SIGNATURE,
                             **{k:d.get(k) for k in ("tts","perturbation","shuffle","mle","phd")})
                    val["missing"]=[k for k in ("tts","perturbation","shuffle","phd","mle") if val[k] is None]
                prev=prior.get(identity)
                if prev and prev[2] and val:
                    ensure(all(prev[2][k]==val[k] or
                        (prev[2][k] is not None and val[k] is not None and abs(prev[2][k]-val[k])<1e-8)
                        for k in ("tts","perturbation","shuffle","mle","phd")),"Different observations on same text")
                if not prev or (group,d["class_rank"])<prev[:2]:
                    prior[identity]=(group,d["class_rank"],val)
    if slug not in ("coffeebank",):
        ensure(any("shards" in r and r["seed"]==42 for r in proof), "Missing initial measurements")
    return prior,proof


def m4ru():
    for model in ("chatGPT","davinci"):
        f=Y/"m4-ru"/("russian_"+model+".jsonl")
        n=0
        for n,r in enumerate(stream_jsonl(f),1):
            ensure(r["source"]=="RuATD_2022","Unexpected origin")
            group="RuATD/"+norm(r["human_text"])
            for lab,field in zip(LABELS,("human_text","machine_text")):
                if isinstance(r[field],str) and r[field].strip():
                    yield dict(id=f.name+":"+str(n)+":"+lab,text=r[field],language="ru",
                             label=lab,split="unspecified",source_group_id=group,
                             generator="human" if lab=="human" else r["model"],domain="RuATD")
        ensure(n==3000,"Unexpected M4 size")


def extra_sem():
    path=Y/"semeval24-multi/subtaskA_dev_multilingual.jsonl"
    counts=Counter()
    for r in stream_jsonl(path):
        if r["source"]=="russian":
            label=LABELS[int(r["label"])]
            counts[label]+=1
            yield dict(id=str(r["id"]),language="ru",split="validation",text=r["text"],label=label,
                       generator=r["model"],domain=r["source"])
    ensure(counts=={"human":1000,"machine":1000},"Wrong SemEval RU release")


def extra_mgt():
    import pyarrow.parquet as pq
    total=Counter()
    for batch in pq.ParquetFile(Y/"mgt1-multi/dev.parquet").iter_batches(batch_size=2048):
        for r in batch.to_pylist():
            total[r["lang"]]+=1
            if r["lang"] in ("en","ru"):
                yield dict(id=str(r["id"]),language=r["lang"],split="validation",text=r["text"],
                           label=LABELS[int(r["label"])],generator=r["model"],domain=r["sub_source"],
                           corpus=r["source"])
    ensure(total["en"]==261849 and total["ru"]==600,"Wrong MGT development split")


def coffee():
    from .science_panel import CONFIG,RU,source_check
    base,_=source_check(ROOT,False)
    for name in CONFIG[RU][2][1:]:
        lab=int(name.endswith("/generated_articles.json"))
        for r in read(base/RU/name):
            ensure(r["source"]==("ai" if lab else "human"),"Coffee label")
            yield dict(id=Path(name).name+"/"+str(r["id"]),text=r["text"],language="ru",split="unspecified",
                       label=LABELS[lab],generator=r.get("model"),domain="science")


def source(slug):
    if slug=="coffeebank":
        yield from coffee()
    elif slug in SPLITS:
        yield from supplemental(slug,SUP/"sources"/slug)
        if slug=="m4":
            yield from m4ru()
    else:
        yield from native_records(slug,X/"sources"/slug)
        if slug=="autex23-eng":
            yield from native_records(slug,Y/slug)
        if slug=="semeval24-multi":
            yield from extra_sem()
        if slug=="mgt1-multi":
            yield from extra_mgt()


def stable_id(slug,r):
    tag="" if r["split"] in ("test","unspecified","bootstrap") else r["split"]+"/"
    return slug+"/"+tag+str(r["id"])


def related(slug,r,key):
    if r.get("topic_id"):
        return "topic:"+str(r["topic_id"])
    if r.get("source_group_id"):
        return slug+"/"+str(r["source_group_id"])
    if slug=="outfox":
        part,_,index=str(r["id"]).split("/")
        return slug+"/"+part+"/"+index
    return key


def scan(slug,blocked):
    from .final18_protect import identity
    seen, proof = old_rows(slug)
    print(slug,"historical",len(seen),[r["run"] for r in proof],flush=True)
    known=set(seen)
    labels=defaultdict(set)
    rows=defaultdict(list)
    ids=set()
    counts=Counter()
    for r in source(slug):
        lang,lab,part=r["language"],r["label"],r["split"]
        counts["input/"+part+"/"+lang+"/"+lab]+=1
        if lang not in ("ru","en") or part not in SPLIT:
            continue
        ensure(lab in LABELS,"Unknown class")
        body=r["text"]
        if not body.strip():
            counts["empty/"+lang+"/"+lab]+=1
            continue
        sha=hexdigest(body.encode())
        key=stable_id(slug,r)
        uid=(part,str(r["id"]),lab,lang,sha)
        old=seen.get(uid)
        known.discard(uid)
        a,b,v=old if old else (2,digest([SCHEMA,slug,lang,part,lab,str(r["id"])]),None)
        ensure((key,lab) not in ids, "Repeated native ID "+key)
        ids.add((key,lab))
        h=norm(body)
        labels[h].add((lab,lang))
        if h in blocked[0] or (part=="test" and identity(slug,r) in blocked[1]):
            counts["protected/"+lang+"/"+lab]+=1
            continue
        if v:
            ensure(v["source_id"]==key,"Old ID changed")
        rows[lang,lab].append(dict(source_id=key,lang=lang,origin="human" if lab=="human" else "generated",
               split=part,native=str(r["id"]),text_sha256=sha,norm=h,group=related(slug,r,key),
               domain=r.get("domain") or r.get("source"),corpus=r.get("corpus"),
               generator=r.get("generator"),text=body,priority=[SPLIT[part],a,b],value=v))
    ensure(not known,f"{len(known)} missing old documents")
    # Handle a repeated text conservatively across both labels and languages.
    aligned={k:[] for k in rows}
    for cell,rr in rows.items():
        seen_norm=set()
        for d in sorted(rr,key=lambda d:(d["priority"],d["source_id"])):
            tag="/".join([*cell,d["split"]])
            h=d["norm"]
            if len(labels[h])>1:
                counts["conflict/"+tag]+=1
            elif h in seen_norm:
                counts["duplicate/"+tag]+=1
            else:
                seen_norm.add(h)
                aligned[cell].append(d)
        rows[cell]=[]
    return aligned,proof,counts


def panorder(groups):
    """Match the original 13-model cycle even after incomplete pairs."""
    by={lab:{d["group"]:d for d in groups["en",lab] if d["priority"][1]==0} for lab in LABELS}
    full={k for k in set(by["human"])&set(by["machine"]) if all(by[lab][k]["value"]["usable"] for lab in LABELS)}
    selected=[(by["human"][k],by["machine"][k]) for k in sorted(full,key=lambda k:by["human"][k]["priority"])]
    used=set(by["human"])|set(by["machine"])
    models=Counter(d["generator"] for d in by["machine"].values())
    ensure(sum(models.values())==500 and len(models)==13,"PAN cycle not recoverable")
    need=models-Counter(g["generator"] for _,g in selected)
    aux={lab:defaultdict(dict) for lab in LABELS}
    for lab in LABELS:
        for d in groups["en",lab]:
            if d["group"] not in used:
                aux[lab][d["group"]][d["generator"]]=d
    additions=[]
    for model in sorted(need):
        chosen=0
        for k in sorted(set(aux["human"])&set(aux["machine"]),
                        key=lambda k:digest([SCHEMA,"pan24",model,k])):
            if k in used or model not in aux["machine"][k]:
                continue
            used.add(k)
            additions.append((next(iter(aux["human"][k].values())),aux["machine"][k][model]))
            chosen+=1
            if chosen>=need[model]+3:
                break
    return selected,additions,dict(models)


def prepare(slug,blocked):
    dest=OUT/slug
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"plan.json").exists():
        plan=read(dest/"plan.json")
        ensure(filehash(dest/"pool.jsonl")==plan["pool"],"Changed plan")
        print(slug,"already sealed",flush=True)
        return
    groups,proof,counts=scan(slug,blocked)
    selected,cycle=[],None
    if slug=="pan24":
        pairs,more,cycle=panorder(groups)
        selected=[d for pair in pairs+more for d in pair]
        counts["complete_groups"]=len(pairs)
    else:
        for (lang,lab),seq in sorted(groups.items()):
            prefix=lang+"/"+lab+"/"
            cap=0
            for d in seq:
                if d["value"]:
                    if not d["value"]["usable"]:
                        counts[prefix+"missing/"+d["split"]+"/"+"+".join(d["value"]["missing"])]+=1
                        continue
                else:
                    n=token_count(d["text"])
                    if n<100:
                        counts[prefix+"under100/"+d["split"]]+=1
                        continue
                    d.update(n_tokens=n)
                cap+=1
                selected.append(d)
                if cap==650:
                    break
            print(slug,lang,lab,"pool",cap,flush=True)
    summary=Counter((d["lang"],d["origin"],d["split"],d["priority"][1],bool(d["value"])) for d in selected)
    estimate={}
    for lang in sorted(set(x["lang"] for x in selected)):
        for origin in ("human","generated"):
            a=[d for d in selected if d["lang"]==lang and d["origin"]==origin][:TARGET]
            estimate[lang+"-"+origin]=dict(n=len(a),observed=sum(bool(r["value"]) for r in a),
                                           pending_tokens=sum(r.get("n_tokens",0) for r in a if not r["value"]))
    for d in selected:
        ensure(d["text_sha256"]==hexdigest(d["text"].encode()),"Unexpected change")
    with (dest/"pool.jsonl").open("xb") as f:
        for d in selected:
            f.write(canonical(d)+b"\n")
    record=dict(schema=SCHEMA,slug=slug,archive=proof,counts=counts,ordered={"/".join(map(str,k)):v for k,v in summary.items()},
                demand=estimate,cycle=cycle,pool=filehash(dest/"pool.jsonl"),protected=filehash(HOME/"protected-v1.json"),
                code=filehash(Path(__file__)))
    seal(dest/"plan.json",record)
    print("READY",slug,estimate,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slug",nargs="*",default=list(SLUGS))
    args=cli.parse_args()
    runtime()
    registry=read(HOME/"protected-v1.json")
    blocked=set(registry["blocked_norm"]),set(registry["blocked_groups"])
    failed=[]
    for slug in args.slug:
        try:
            ensure(slug in SLUGS,"Unknown track")
            prepare(slug,blocked)
        except Exception:
            failed.append(slug)
            print("FAILED",slug,flush=True)
            traceback.print_exc()
    print("Incomplete",failed,flush=True)
    if failed:
        raise SystemExit(2)


if __name__=="__main__":
    main()
