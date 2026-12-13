"""Verify topic-reader answers against both complete texts and quantify order sensitivity."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import unicodedata
import zipfile

from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read
from .independence import delta
from .purpose_reader import STUDY, RUNS, SCHEMA, build, request, history
from .replication import seal, ensure

SCORES = ("same", "together", "gap_g")
CHECKS = ("parsed","anchors","strict")


def unique(pairs):
    out = dict(pairs)
    if len(out)!=len(pairs):
        raise ValueError("Repeated key")
    return out


def plain(s):
    return " ".join(unicodedata.normalize("NFC",s).split())


def decode(raw,schema,pair,flip):
    txt=raw.strip()
    if txt.startswith(('\x60\x60\x60json\n','\x60\x60\x60\n')) and txt.endswith('\n\x60\x60\x60'):
        txt=txt.split("\n",1)[1][:-4].strip()
    try:
        row=json.loads(txt,object_pairs_hook=unique)
    except ValueError:
        return dict(error="not_json")
    if (not isinstance(row,dict) or set(row)!=set(schema) or
        not all(isinstance(v,str) and v.strip() for v in row.values()) or
        any(row[k] not in schema[k].split("|") for k in ("topic","purpose","evidence_gap"))):
        return dict(error="bad_schema")
    quotes=[plain(row["quote_"+k]) for k in ("a","b")]
    anchors=[q in plain(text) for q,text in zip(quotes,pair,strict=True)]
    strict=[ok and 5<=len(q.split())<=18 for ok,q in zip(anchors,quotes,strict=True)]
    known=row["topic"]=="same"
    flag=row["evidence_gap"]
    form="A_only" if flip else "B_only"
    return dict(parsed=True,anchors=all(anchors),strict=all(strict),matches=anchors,
                sizes=[len(q.split()) for q in quotes],topic=row["topic"],purpose=row["purpose"],
                same=known,together=known and row["purpose"]=="compatible",
                gap_g=flag in (form,"both"),gap_h=flag not in (form,"unclear","none"),
                gap_unclear=flag=="unclear")


def decision(folder,key,meta,reader,template,pair):
    signature=digest(request(reader,template,meta["lang"],pair))
    records=history(folder,signature)
    ensure(records and all(a["key"]==key for a in records),"Missing reader attempt")
    item=records[-1]
    result=dict(key=key,trials=len(records),signature=signature,lang=meta["lang"],flip=meta["flip"])
    if item["state"]!="received":
        return dict(result,error=item["state"])
    response=item["response"]
    result.update(model=response["meta"]["model"],fingerprint=response["meta"]["system_fingerprint"],
                  usage=response["meta"]["usage"])
    if response["meta"]["finish_reason"]!="stop":
        return dict(result,error="no_stop")
    return dict(result,**decode(response["raw"],template["schema"],pair,meta["flip"]))


def overview(ids,rows,reversed_rows):
    kept=[rows[i] for i in ids if i in rows]
    other=[(rows[i],reversed_rows[i]) for i in ids if i in reversed_rows]
    out=dict(assigned=len(ids),complete=len(kept),errors=dict(Counter(r["error"] for r in kept if "error" in r)),
             reversed=len(other))
    for key in CHECKS:
        accept=[r for r in kept if r.get(key)]
        aligned=[(a,b) for a,b in other if a.get(key) and b.get(key)]
        info=dict(n=len(accept),topic=dict(Counter(r["topic"] for r in accept)),
                  purpose=dict(Counter(r["purpose"] for r in accept)),
                  gaps_unknown=sum(r["gap_unclear"] for r in accept), reversed=len(aligned))
        for label in SCORES:
            info[label]=sum(r[label] for r in accept)
        info["differences"]={k:sum(a[k]!=b[k] for a,b in aligned)
                             for k in ("topic","purpose","together","gap_g")}
        info["both_same_task"]=sum(a["together"] and b["together"] for a,b in aligned)
        out[key]=info
    return out


def compare(ids,left,right):
    out=dict(assigned=len(ids))
    for check in CHECKS:
        ok=[i for i in ids if left.get(i,{}).get(check) and right.get(i,{}).get(check)]
        info=dict(n=len(ok))
        if ok:
            for outcome in SCORES:
                # The signed quantity is the change second minus first.
                changes=delta([int(left[i][outcome]) for i in ok],[int(right[i][outcome]) for i in ok])
                info[outcome]=dict(increase=changes["more_in_second"],decrease=changes["less_in_second"],
                                   same=changes["equal"],change=-changes["mean_reduction"],
                                   p_two_sided=changes["p_two_sided"])
        out[check]=info
    return out


def package(dest):
    names=["plan.json","archives.json","final.json",*[p.relative_to(dest).as_posix()
           for p in sorted((dest/"answers").glob("*/attempt-*.json"))]]
    archive=dest/"review.zip"
    if not archive.exists():
        tmp=archive.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for name in names:
                z.write(dest/name,name)
        tmp.replace(archive)
    with zipfile.ZipFile(archive) as z:
        ensure(z.namelist()==names and all(hexdigest(z.read(k))==filehash(dest/k) for k in names),
               "Review archive mismatch")
    seal(dest/"review.receipt.json",dict(files=len(names),size=archive.stat().st_size,
              study=STUDY,sha256=filehash(archive),panel=dest.name,final=filehash(dest/"final.json")))


def analyze(root,panel,verify):
    dest,plan,pairs,_=build(root,panel,verify=verify)
    template=read(SCHEMA)
    subjects=plan["assigned"]
    series={k:{"main":{},"reverse":{},"scopes":{}} for k in plan["runs"]}
    for key,meta in plan["records"].items():
        folder=dest/"answers"/key
        obs=decision(folder,key,meta,plan["reader"],template,pairs[key])
        target=series[meta["run"]]["reverse" if meta["repeat"] else "main"]
        ensure(meta["sid"] not in target, "Duplicate assessment")
        target[meta["sid"]]=obs
    result=dict(code=filehash(Path(__file__)), plan=filehash(dest/"plan.json"), study=STUDY, panel=panel,
                arms=series, comparisons={}, final=verify)
    for lang in ("all","ru","en"):
        ids=sorted(k for k,v in subjects.items() if lang=="all" or v["lang"]==lang)
        compared={}
        for name,group in series.items():
            summary=overview(ids,group["main"],group["reverse"])
            group["scopes"][lang]=summary
            strict=summary["strict"]
            print(lang,name,"assigned, complete, parsed, anchors, strict",summary["assigned"],
                  summary["complete"],*[summary[k]["n"] for k in CHECKS],"topic, task, gap",
                  *[strict[k] for k in SCORES],"reverse",strict["reversed"],strict["differences"],flush=True)
            for before,rows in compared.items():
                entry=result["comparisons"].setdefault(before+"->"+name,{})
                entry[lang]=compare(ids,rows,group["main"])
            compared[name]=group["main"]
    if verify:
        result["archives"]=filehash(dest/"archives.json")
    seal(dest/("final.json" if verify else "provisional.json"),result)
    if verify:
        package(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("panel",choices=tuple(RUNS))
    parser.add_argument("--archives",action="store_true")
    args=parser.parse_args()
    base=args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base/"checks"/(STUDY+"-"+args.panel+".lock")):
        analyze(base,args.panel,args.archives)
