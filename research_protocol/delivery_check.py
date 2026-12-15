"""Census of full responses and control documents, with a separate non-delivery screen."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import unicodedata

from generation.protocol import settings
from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.segment_source import open_parent
from .assignment import FIXED
from .extract_plan import EXTRACT
from .materialize import PROSPECTIVE, REFRESHED
from .order_review import collect
from .purpose_reader import history, PARALLEL
from .replication import seal, ensure
from .stage_design import DESIGN
from .writing import stage_info

ID = "full-delivery-55-v1"
SCHEMA = Path(__file__).with_name("delivery_check.json")
DISCOVERY = tuple([v[0] for v in PROSPECTIVE.values()]+[v[0] for v in FIXED.values()]+list(EXTRACT.values()))
REFRESH = tuple([v[0] for v in REFRESHED.values()]+[v[0] for v in DESIGN.values()])
PANELS = {"discovery":(120,DISCOVERY),"refresh":(240,REFRESH)}
CATEGORIES = ("work","blocked","mixed","unclear")
PATTERNS = {
    "first_person": (
        r"\b(?:i|we)\s+(?:am |are )?(?:sorry|cannot|can't|can’t|unable|need |do not have|don't have|lack |would need)",
        r"\b(?:я|мы)\s+(?:не\s+(?:мо[гж]|располага|име[ею]|смог)|вынужден|нужда)|к сожалению.{0,80}(?:задани|запрос|не могу)"),
    "request": (
        r"\b(?:please (?:send|provide|share|attach|supply|upload|paste)|your (?:request|prompt|instructions?)|as an ai)\b",
        r"\b(?:пришлите|пред[оа]ставьте|перешлите|загрузите|приложите|ваш\w* (?:запрос|задани)|как языковая модель)"),
    "missing": (
        r"\b(?:were not (?:provided|supplied|included)|not been (?:provided|supplied)|not (?:available|provided) in (?:the |your )?(?:request|prompt|materials)|cannot be (?:completed|undertaken|written|produced)|requested (?:text|analysis|document|article|work))\b",
        r"(?:не (?:предоставлен|приложен|передан|может быть выполн)|отсутств.{0,50}(?:запрос|задани|приложен|передан)|выполн.{0,22}(?:запрос|задани)|(?:подготов|напис).{0,30}(?:требуется|необходимо|невозможно))"),
    "editor": (
        r"\[(?:insert|missing|date|source|name|not provided|citation|placeholder|add|укаж|встав|дат[ауы]|источник|не указан|добав)",
        r"\b(?:the (?:prompt|provided (?:materials|information))|в (?:предоставленн|переданн)\w+ (?:материал|сведени|данн|запрос)|согласно заданию)"),
}


def scan(text):
    """High-recall flags from both languages, irrespective of language assigned."""
    raw = unicodedata.normalize("NFKC"," ".join(text.split())).casefold()
    return sorted(k for k,options in PATTERNS.items() if any(re.search(p,raw) for p in options))


def normalized(text):
    return " ".join(text.split())


def strict_object(items):
    result = dict(items)
    if len(items)!=len(result):
        raise ValueError("Duplicate key")
    return result


def decode(raw,text):
    try:
        obj = json.loads(raw,object_pairs_hook=strict_object)
    except ValueError:
        return dict(state="invalid",error="json")
    if (type(obj)!=dict or set(obj)!={"state","evidence"} or obj["state"] not in CATEGORIES
            or not isinstance(obj["evidence"],str)):
        return dict(state="invalid",error="schema")
    quote = normalized(obj["evidence"])
    pos = normalized(text).find(quote)
    flagged = obj["state"] in ("blocked","mixed")
    if (flagged and (pos<0 or not 3<=len(quote.split())<=20)) or (not flagged and obj["evidence"]):
        return dict(state="invalid",error="quote",raw_vote=obj["state"])
    return dict(state=obj["state"],offset=pos if flagged else None,nchars=len(quote))


def payload(reader, template, lang, body):
    prompt = json.dumps(dict(document=body),ensure_ascii=False)
    return dict(reader,messages=[dict(role="system",content=template[lang]),dict(role="user",content=prompt)])


def population(root,n,names):
    """Reconstruct H exactly once per assignment and G once per successful response."""
    records,materials,inputs = {},{},{}
    assigned = {}
    manifest_hash = None

    def append(arm,sid,text,sha):
        ensure(hexdigest(text.encode())==sha and text.strip(),"Input digest")
        key = digest([ID,assigned[sid]["lang"],sha])
        ensure(materials.setdefault(key,text)==text,"Collision")
        records.setdefault(arm,{})[sid] = dict(key=key,sha256=sha,chars=len(text),signals=scan(text))

    for name in names:
        base = root/"lab/runs"/name/"result"
        stamp = {k:filehash(base/k) for k in ("input/manifest.json","cohort.json","generation/snapshot.json")}
        cohort = read(base/"cohort.json")
        if not assigned:
            manifest_hash = stamp["input/manifest.json"]
            source = read(base/"input/manifest.json")["documents"]
            assigned = {s["source_id"]:{k:s[k] for k in ("lang","quintile","sha256","duplicate_group")}
                        for s in source}
            ensure(len(assigned)==len(source)==len({s["duplicate_group"] for s in source})==n
                   and not any(s["is_test"] for s in source),"Unexpected group or test document")
            for s in source:
                body = (base/"input").joinpath(*safe_parts(s["path"])).read_bytes().decode()
                append("H",s["source_id"],body,s["sha256"])
        ensure(stamp["input/manifest.json"]==manifest_hash and not read(base/"conditions.json")["synthetic"]
               and set(assigned)=={r["source_id"] for r in cohort} and len(cohort)==n,"Changed panel")
        missing = {}
        records[name] = {}
        for r in cohort:
            sid = r["source_id"]
            ensure(assigned[sid]["lang"]==r["lang"] and assigned[sid]["sha256"]==r["source_sha256"]
                   and assigned[sid]["duplicate_group"]==r["duplicate_group"], "Identity drift")
            if r["status"]!="ok":
                ensure(r["status"]=="excluded" and r["reason"],"Unknown admission")
                missing[sid] = r["reason"]
                continue
            body = base.joinpath(*safe_parts(r["article_path"])).read_bytes().decode()
            reply = stage_info(base,sid,"article")[1]
            ensure(body==reply["normalized"] and reply["meta"]==r["article_meta"]
                   and reply["meta"]["finish_reason"]=="stop","Response drift")
            append(name,sid,body,r["article_sha256"])
        inputs[name] = dict(files=stamp,loss=missing)
    return assigned,records,materials,inputs


def prepare(root,target,panel):
    n,names = PANELS[panel]
    docs,records,materials,inputs = population(root,n,names)
    cfg = settings({})
    reader = dict(model=cfg["model"],stream=True,stream_options=dict(include_usage=True),
                  reasoning_effort="low",chat_template_kwargs=dict(thinking=True),
                  seed=42,max_completion_tokens=65536)
    ensure(cfg["concurrency"]==PARALLEL==20 and reader["seed"]==cfg["seed"],"Reader profile")
    template = read(SCHEMA)
    requests = {}
    for arm,rows in records.items():
        for sid,item in rows.items():
            key = item["key"]
            msg = payload(reader,template,docs[sid]["lang"],materials[key])
            ensure(json.loads(msg["messages"][-1]["content"])=={"document":materials[key]} and
                   requests.setdefault(key,msg)==msg, "Changed or truncated document")
            history(target/"answers"/key,digest(msg))
    ensure(len(requests)==len(materials),"Omitted document")
    spec = dict(id=ID,panel=panel,reader=reader,concurrency=PARALLEL,deadline=7200,
                provider_profile=digest(cfg),template=filehash(SCHEMA),code=filehash(Path(__file__)),
                protocol=filehash(Path(__file__).with_name("delivery-check.md")),
                helpers={k:filehash(Path(__file__).with_name(k+".py")) for k in
                         ("purpose_reader","order_review","writing")},
                assigned=docs,records=records,inputs=inputs,
                invitations={k:digest(req) for k,req in requests.items()})
    seal(target/"design.json",spec)
    for arm,rows in records.items():
        print(arm,len(rows),"short",sum(v["chars"]<1750 for v in rows.values()),
              "screen",sum(bool(v["signals"]) for v in rows.values()),
              dict(Counter(x for v in rows.values() for x in v["signals"])),flush=True)
    print("prepared",len(requests),filehash(target/"design.json"),flush=True)
    return cfg,spec,materials,requests


def grouped(rows,answers,ids):
    group = [rows[i] for i in ids if i in rows]
    votes = Counter(answers[v["key"]]["state"] for v in group)
    flagged = [v for v in group if answers[v["key"]]["state"] in ("blocked","mixed")]
    ensure(sum(votes.values())==len(group),"Missing results")
    cross = Counter(("lex" if v["signals"] else "quiet")+"-"+answers[v["key"]]["state"] for v in group)
    return dict(assigned=len(ids),completed=len(group),generation_loss=len(ids)-len(group),
                votes=dict(votes),screen=dict(cross),flags=len(flagged),
                flags_5000plus=sum(v["chars"]>5000 for v in flagged),
                flags_below1750=sum(v["chars"]<1750 for v in flagged))


def check_archives(root,spec):
    references = {}
    for name,pin in spec["inputs"].items():
        with open_parent(root/"lab/exports"/(name+".zip")) as package:
            ensure(name==package.run_id and not package.conditions["synthetic"]
                   and all(package.files[k]["sha256"]==v for k,v in pin["files"].items()),"Archive drift")
            for r in package.json("cohort.json"):
                i = r["source_id"]
                ensure(package.files[r["source_path"]]["sha256"]==spec["records"]["H"][i]["sha256"],
                       "Changed H")
                if r["status"]=="ok":
                    ensure(package.files[r["article_path"]]["sha256"]==spec["records"][name][i]["sha256"],
                           "Changed G")
            references[name] = package.lineage
    return references


def score(root,target,spec,materials,final):
    answers = {}
    for key,signature in spec["invitations"].items():
        records = history(target/"answers"/key,signature)
        ensure(records and all(a["key"]==key for a in records),"Missing attempt")
        last = records[-1]
        if last["state"]!="received":
            result = dict(state="invalid",error=last["state"])
        elif last["response"]["meta"]["finish_reason"]!="stop":
            result = dict(state="invalid",error="no_stop")
        else:
            result = decode(last["response"]["raw"],materials[key])
        answers[key] = dict(result,attempts=digest(records),n=len(records))
    data = dict(design=filehash(target/"design.json"),answers=answers,scopes={})
    for lang in ("ALL","ru","en"):
        ids = sorted(i for i,d in spec["assigned"].items() if lang=="ALL" or d["lang"]==lang)
        summary = data["scopes"][lang] = {}
        for arm,rows in spec["records"].items():
            summary[arm] = grouped(rows,answers,ids)
            print(lang,arm,summary[arm]["votes"],"over5000",summary[arm]["flags_5000plus"],flush=True)
    seal(target/"preview.json",data)
    if final:
        seal(target/"final.json",dict(data,archives=check_archives(root,spec)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("panel",choices=PANELS)
    parser.add_argument("action",choices=("prepare","read","score","verify"))
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    folder = base/"reviews"/ID/args.panel
    os.umask(0o077)
    with lock(folder/".lock"):
        cfg,spec,materials,items = prepare(base,folder,args.panel)
        if args.action=="read":
            collect(base,folder,cfg,items)
        if args.action!="prepare":
            score(base,folder,spec,materials,args.action=="verify")
