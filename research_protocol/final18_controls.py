"""Additional public controls, with the original pairing whenever documented.

Read only public artifacts on the research server. Never infer test labels.
Only materialize text-level measurement input after freezing deterministic ranks.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, canonical
from .assessment import ensure
from .final18_external import HOME, OUT, Y, SCHEMA, TARGET, SPLIT, LABELS, runtime, norm, tokenizer
from .final18_measure import load, evaluate, batch_run, FIELDS
from .replication import seal

CONTROL="final18-controls-v1"
PLAIN=("coat","ainl")
PAIRED=("detectrl-x","gpabench2","raid")
INFO=Y/"source-info"
SOURCES=Path(__file__).with_name("final18_sources.md")
TWO=("human","generated")
SPLITS=("test","validation","train")


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def human_or_machine(label):
    ensure(type(label) is int and label in (0,1),"Unknown label")
    return TWO[label]


def documents(slug,lang,part,side,native,body,group=None,domain=None,model=None):
    ensure(side in TWO and part in SPLITS and isinstance(body,str),"Unknown input")
    tag=slug+"/"+lang+"/"+part+"/"+str(native)
    lab=LABELS[TWO.index(side)]
    return dict(lang=lang,split=part,origin=side,native=str(native),source_id=tag,
                text=body,norm=norm(body),text_sha256=hexdigest(body.encode()),
                group=slug+"/"+str(group) if group is not None else tag,domain=domain,generator=model,
                priority=[SPLIT[part],2,digest([SCHEMA,slug,lang,part,lab,str(native)])],value=None)


def coat(note):
    import pyarrow.parquet as pq
    rev=read(INFO/"coat.json")
    note.update(repo=rev["id"],revision=rev["sha"],source="binary",test_label=-1)
    for part,size in zip(SPLITS,(48714,24628,172398),strict=True):
        table=pq.ParquetFile(Y/"coat"/(part+".parquet"))
        ensure(table.metadata.num_rows==size and table.schema.names==["id","text","label"],"CoAT version")
        for batch in table.iter_batches(batch_size=2048):
            for d in batch.to_pylist():
                if part=="test":
                    ensure(d["label"]==-1,"Private test changed")
                    continue
                yield [documents("coat","ru",part,human_or_machine(d["label"]),d["id"],d["text"])]
    note["unlabelled"]={"test":48714}


def ainl(note):
    path=Y/"ainl"
    for r in read(INFO/"ainl.json"):
        raw=(path/r["name"]).read_bytes()
        ensure(len(raw)==r["size"] and hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==r["sha"],
               "AINL Git object mismatch")
    test=list(read_csv(path/"test.csv"))
    dev=list(read_csv(path/"dev.csv"))
    gold=list(read_csv(path/"dev_full.csv"))
    train=list(read_csv(path/"train.csv"))
    ensure(list(map(len,(test,dev,gold,train)))==[6169,10978,10978,35158] and
           all(set(r)=={"id","text"} for r in test+dev),"Unknown AINL release")
    bytext={r["text"]:r["id"] for r in dev}
    ensure(len(bytext)==len(gold)==len({r["text"] for r in gold}) and
           set(bytext)=={r["text"] for r in gold},"Ambiguous development IDs")
    note.update(revision=read(INFO/"ainl-release.json")["sha"],unlabelled={"test":len(test)},
                validation_source="dev_full.csv labels linked to dev.csv by unique verbatim text",
                hidden_generator="unknown",published_pairs=False)
    for part,rows,h in (("validation",gold,"abstract"),("train",train,"human")):
        others={"gpt-4-turbo","gemma-2-27b","llama-3.3-70b"}
        if part=="validation":
            others.add("unknown")
        ensure({r["label"] for r in rows}==others|{h},"AINL labels")
        for i,r in enumerate(rows):
            native=bytext[r["text"]] if part=="validation" else str(i)
            yield [documents("ainl","ru",part,human_or_machine(int(r["label"]!=h)),
                             native,r["text"],domain="scientific abstract",model=r["label"])]


def dx(note):
    rev=read(INFO/"dx.json")
    path=Y/"dx/general.json"
    note.update(repo=rev["id"],revision=rev["sha"],source="Binary/binary_general_open.json")
    ensure(filehash(path)=="815be1667a5e7404d9e513ab339c214c713bd7ac4eb46f375fa0a26bf2dfc15f",
           "DetectRL-X content changed")
    rows=read(path)
    ensure(len(rows)==124800,"DetectRL-X row count")
    for i,r in enumerate(rows):
        if r["lang"] not in ("english","russian"):
            continue
        lang=r["lang"][:2]
        group=norm(r["human_written_text"])
        yield [documents("detectrl-x",lang,r["split"],side,str(i)+"/"+side,r[k],
                         group,r["domain"],"human" if side=="human" else r["model"])
               for side,k in zip(TWO,("human_written_text","llm_generated_text"),strict=True)]


def gpa(note):
    import torch
    meta=read(INFO/"gpa.json")
    files={d["key"]:d for d in meta["files"]}
    note.update(record=meta["id"],source="Task 1 GPT-WRI",prompts=[1,2,3,4],release_order=True,
                assignment="reconstructed per file, random_split 40000/10000 in JSON insertion order",
                torch=str(torch.__version__),seed=100)
    idx=torch.randperm(50000,generator=torch.Generator().manual_seed(100)).tolist()
    test=set(idx[40000:])
    note["index_sha256"]=digest(idx)
    for topic in ("CS","HSS","PHX"):
        path=Y/"gpa"/(topic+".zip")
        ensure("md5:"+hashlib.md5(path.read_bytes()).hexdigest()==files[path.name]["checksum"],
               "GPABench2 Zenodo receipt")
        with ZipFile(path) as z:
            human=json.loads(z.read(topic+"/ground.json"))
            responses=[json.loads(z.read(topic+"/gpt_task1_prompt"+str(i)+".json")) for i in range(1,5)]
        ensure(len(human)==50000 and all(list(human)==list(b) for b in responses),
               "CheckGPT feature order incompatible with split")
        for pos,(row_id,h) in enumerate(human.items()):
            part="test" if pos in test else "train"
            group=hexdigest(str(h["id"]).encode())
            prefix=topic+"/"+row_id
            docs=[documents("gpabench2","en",part,"human",prefix+"/ground",h["abstract"],group,topic,"human")]
            title=" ".join(h["title"].casefold().split())
            for i,b in enumerate(responses,1):
                machine=b[row_id]
                ensure(h["id"]==machine["id"] and title==" ".join(machine["title"].casefold().split()),
                       "Unverified GPABench2 parent")
                docs.append(documents("gpabench2","en",part,"generated",prefix+"/prompt"+str(i),
                                      machine["abstract"],group,topic,"GPT-WRI/"+str(i)))
            for d in docs:
                d["title_group"]=norm(title)
                d["position"]=pos
            yield docs
        del human,responses


def raid(note):
    path=Y/"raid"/"train_none.csv"
    ensure(path.stat().st_size==801662741,"RAID size")
    note.update(source="https://dataset.raid-bench.xyz/train_none.csv",unlabelled_test=True)
    by_source=defaultdict(list)
    csv.field_size_limit(3000000)
    for r in read_csv(path):
        ensure(r["attack"] in ("none","") and r["generation"] is not None,"Unexpected RAID data")
        origin="human" if r["model"]=="human" else "generated"
        g=r["id"] if origin=="human" else r["source_id"]
        ensure(g,"RAID missing source")
        by_source[g].append(documents("raid","en","train",origin,r["id"],r["generation"],g,
                                      r["domain"],r["model"]))
    for group,docs in by_source.items():
        humans=[d for d in docs if d["origin"]=="human"]
        ensure(len(humans)<=1,"RAID group with multiple originals")
        if not humans:
            note["missing_source"]=note.get("missing_source",0)+len(docs)
            continue
        yield [humans[0]]+[d for d in docs if d["origin"]=="generated"]


READERS={"detectrl-x":dx,"gpabench2":gpa,"ainl":ainl,"coat":coat,"raid":raid}


def paths(slug):
    area=Y/{"detectrl-x":"dx","gpabench2":"gpa"}.get(slug,slug)
    names={"gpabench2":["gpa.json"],"coat":["coat.json"],"detectrl-x":["dx.json"],
           "ainl":["ainl-release.json","ainl.json"],"raid":[]}[slug]
    inputs=[INFO/n for n in names]+[p for p in area.iterdir() if p.suffix in (".parquet",".json",".csv",".zip")]
    return {str(p.relative_to(Y)):filehash(p) for p in sorted(inputs)}


def _scan(slug,blocked):
    """Deduplicate before selection, with a stricter priority for the human parent."""
    meta,seen_id,mask,counts={},set(),{},Counter()
    groups=defaultdict(list)
    for pack in READERS[slug](meta):
        h=pack[0]
        if slug in PAIRED:
            ensure(h["origin"]=="human" and all(r["group"]==h["group"] and r["origin"]=="generated"
                   and r["lang"]==h["lang"] and r["split"]==h["split"] for r in pack[1:]),"Partial group")
        key=(h["lang"],"pair" if slug in PAIRED else h["origin"])
        for d in pack:
            counts["/".join(("input",d["lang"],d["split"],d["origin"]))]+=1
            id_=d["source_id"]
            ensure(id_ not in seen_id,"Ambiguous source identifier")
            seen_id.add(id_)
            nm=d["norm"]
            mask[nm]=mask.get(nm,0) | 1 << (TWO.index(d["origin"])+2*int(d["lang"]=="en"))
        groups[key].append(pack)
    print("read",slug,len(seen_id),len(mask),flush=True)
    del seen_id
    bycell=defaultdict(list)
    for cell,packs in groups.items():
        seen=set()
        parent=set()
        for pack in sorted(packs,key=lambda p:(p[0]["priority"],p[0]["source_id"])):
            h=pack[0]
            key="/".join([cell[0],h["split"],cell[1]])
            bad=any(d["norm"] in blocked for d in pack)
            if bad:
                counts["protected/"+key]+=1
                continue
            marks={h["group"],h["norm"]}
            if "title_group" in h:
                marks.add(h["title_group"])
            if not marks.isdisjoint(parent):
                counts["overlap_groups/"+key]+=1
                continue
            parent.update(marks)
            retained=[]
            for d in [h]+sorted(pack[1:],key=lambda v:v["priority"]):
                nm=d["norm"]
                if not d["text"].strip() or nm==norm(""):
                    counts["empty/"+key]+=1
                elif mask[nm].bit_count()!=1:
                    counts["conflict/"+key]+=1
                elif nm in seen:
                    counts["overlap_doc/"+key]+=1
                else:
                    retained.append(d)
                    seen.add(nm)
            if h in retained and len(retained)>int(slug in PAIRED):
                bycell[cell].append(retained)
            else:
                counts["broken/"+key]+=1
    return meta,counts,bycell


def eligible(cell,packs,counts,need):
    """Inspect in priority order, retaining the ordered set of possible substitutes."""
    chosen=[]
    for off in range(0,len(packs),256):
        block=packs[off:off+256]
        texts=[d["text"] for pack in block for d in pack]
        lengths=iter(map(len,tokenizer()(texts,add_special_tokens=False,return_attention_mask=False,
                                        truncation=False,verbose=False)["input_ids"]))
        for pack in block:
            ok=[]
            for d in pack:
                n=next(lengths)
                if n<100:
                    counts["/".join(("short",d["lang"],d["split"],d["origin"]))]+=1
                    continue
                d.update(n_tokens=n)
                ok.append(d)
            if pack[0] in ok and len(ok)>int(cell[1]=="pair"):
                chosen.append(ok)
                if len(chosen)==need:
                    return chosen
    return chosen


def prepare(slug):
    area=OUT/slug
    area.mkdir(exist_ok=True,parents=True)
    fn=area/"plan.json"
    hashes=paths(slug)
    if fn.is_file():
        plan,pool=load(slug)
        ensure(plan["sources"]==hashes and plan["study"]==CONTROL,"Changed control data")
        return
    block=HOME/"protected-v1.json"
    meta,counts,cells=_scan(slug,set(read(block)["blocked_norm"]))
    print(slug,"unique",[(k,len(v)) for k,v in cells.items()],flush=True)
    selection=[]
    train=[]
    for cell,packs in sorted(cells.items()):
        selected=eligible(cell,packs,counts,640)
        print(slug,cell,"candidates",len(selected),"proposed",Counter(p[0]["split"] for p in selected[:TARGET]),
              "tokens",sum(d["n_tokens"] for p in selected[:TARGET] for d in p[:2]),flush=True)
        for group in selected:
            selection.extend(group)
        # Keep eligibility for training separate. No length conditioning, no metrics in this list.
        occupied={d["group"] for group in selected for d in group}
        n=0
        for pack in packs:
            if pack[0]["split"]!="train" or pack[0]["group"] in occupied:
                continue
            train.extend(pack[:2])
            n+=1
            if n==1600:
                break
    ensure(selection,"No candidates")
    for name,data in (("pool",selection),("train-candidates",train)):
        file=area/(name+".jsonl")
        blob=b"".join(canonical(d)+b"\n" for d in data)
        if file.is_file():
            ensure(filehash(file)==hexdigest(blob),"Staged pool differs")
        else:
            with file.open("xb") as f:
                f.write(blob)
    seal(fn,dict(slug=slug,study=CONTROL,paired=slug in PAIRED,information=meta,counts=counts,
                 sources=hashes,protected=filehash(block),schema=SCHEMA,code=filehash(Path(__file__)),
                 protocol=filehash(SOURCES),pool=filehash(area/"pool.jsonl"),train=filehash(area/"train-candidates.jsonl")))


def collect(pool,paired):
    count=Counter()
    groups=defaultdict(list)
    checks=[]
    if paired:
        lookup=defaultdict(list)
        for d in pool:
            lookup[d["group"]].append(d)
        for group,pack in lookup.items():
            h=pack[0]
            lang=h["lang"]
            if count[lang]>=TARGET or h["value"] and not h["value"]["usable"]:
                continue
            options=[d for d in pack[1:] if d["value"] is None or d["value"]["usable"]]
            if not options:
                continue
            g=options[0]
            ensure(h["origin"]=="human" and g["origin"]=="generated" and g["lang"]==lang,
                   "Parent mismatch")
            count[lang]+=1
            if h["value"] and g["value"]:
                groups[lang,"human"].append(h)
                groups[lang,"generated"].append(g)
            else:
                checks.extend(d for d in (h,g) if d["value"] is None)
    else:
        for d in pool:
            k=(d["lang"],d["origin"])
            if count[k]>=TARGET or d["value"] and not d["value"]["usable"]:
                continue
            count[k]+=1
            if d["value"]:
                groups[k].append(d)
            else:
                checks.append(d)
    return groups,checks


def complete(slug):
    area=OUT/slug
    plan,pool=load(slug)
    ensure(plan["study"]==CONTROL and plan["sources"]==paths(slug),"Changed source")
    seq=[]
    while True:
        groups,checks=collect(pool,plan["paired"])
        if not checks:
            break
        part=checks[:172]
        target=area/"measurement"/f"part-{len(seq):03d}"
        vals=batch_run(target,part,full=False)
        for d,v in zip(part,vals,strict=True):
            ensure(v["source_id"]==d["source_id"] and d["value"] is None and d["n_tokens"]==v["n_tokens"],
                   "Unexpected measured row")
            d["value"]=v
        seq.append(filehash(target/"values.json"))
    all_rows=[]
    roots={}
    for lang in sorted({p["lang"] for p in pool}):
        rows=[d for s in TWO for d in groups[lang,s]]
        print("verified",slug,lang,[len(groups[lang,s]) for s in TWO],flush=True)
        if len(rows)!=TARGET*2:
            continue
        if plan["paired"]:
            ensure([d["group"] for d in groups[lang,TWO[0]]]==[d["group"] for d in groups[lang,TWO[1]]],
                   "Unlinked pair")
        point=evaluate(rows)
        label=area/(lang+"-complete.json")
        seal(label,dict(plan=filehash(area/"plan.json"),roster=[{k:v for k,v in d.items() if k!="text"}
                   for d in rows],metrics=point))
        roots[lang]=filehash(label)
        print("sealed",slug,lang,[round(point[k],6) for k in FIELDS],flush=True)
        all_rows.extend(rows)
    if set(roots)=={"ru","en"}:
        point=evaluate(all_rows)
        seal(area/"all-complete.json",dict(roots=roots,metrics=point))
        print("bilingual",slug,[round(point[k],6) for k in FIELDS],flush=True)
    seal(area/"execution.json",dict(rounds=seq,complete=sorted(roots),
         losses=[dict(id=d["source_id"],why=d["value"]["missing"]) for d in pool
                 if d["value"] and not d["value"]["usable"]]))


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slug",nargs="+",choices=sorted(READERS))
    cli.add_argument("--measure",action="store_true")
    args=cli.parse_args()
    runtime()
    import traceback
    failed=[]
    for slug in args.slug:
        try:
            dest=OUT/slug
            dest.mkdir(exist_ok=True,parents=True)
            with lock(dest/"driver.lock"):
                prepare(slug)
                if args.measure:
                    complete(slug)
        except Exception:
            failed.append(slug)
            print("failed",slug,flush=True)
            traceback.print_exc()
    print("failed cases",failed,flush=True)
    if failed:
        raise SystemExit(2)


if __name__=="__main__":
    main()
