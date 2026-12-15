"""Identify literal human to draft to revision links in the classification release."""
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.io import canonical, filehash, hexdigest
from research_reproduction.sampling import stream_jsonl
from .assessment import ensure
from .fresh_input import normalized
from .trace_composition import LANGUAGE, PROMPTS, pinned
from .uncertainty import load

STUDY = "trace-chains-v1"
SEED = 2026121504
PANELS = (("ru","article"),("en","article"),("en","paper_abstract"))
N = 192
ROLES = ("human","draft","revision")


def rank(*ids):
    return hexdigest(canonical([STUDY,SEED,*ids]))


def eligible(group):
    humans = [x for x in group if x["label"]=="human"]
    if len(humans)!=1:
        return
    h = humans[0]
    if not h["text"] or len(h["text"].split()) < 100:
        return
    writers = [x for x in group if x["label"]=="ai" and x["prompt_type"]!="update"]
    for u in group:
        if u["prompt_type"]!="update" or u["label"]!="ai" or not u["prompt"]:
            continue
        parents = [b for b in writers if b["text"] and b["text"] in u["prompt"]]
        if len(parents)!=1:
            continue
        b = parents[0]
        if (b["data_type"]==u["data_type"]==h["data_type"] and
                h["text"] in (b["prompt"] or "")):
            yield h,b,u


def exclusions(root,lang):
    topics, sha, sources = set(), set(), {}
    for trial in ("external","redraw"):
        rows, evidence = load(root/"assessment"/trial/("llmtrace-"+lang))
        ensure(len(rows)==1000,"Wrong exclusion set")
        topics.update(str(x["topic_id"]) for x in rows)
        sha.update(x["text_sha256"] for x in rows)
        sources[trial] = evidence["observations_sha256"]
    return topics,sha,sources


def choose(groups, lang, domain, excluded, used, n):
    topics, sha = excluded
    pool = {}
    counts = Counter()
    for topic,rows in groups.items():
        for triple in eligible(rows):
            if triple[0]["data_type"]!=domain:
                continue
            counts["linked"] += 1
            if topic in topics or any(hexdigest(x["text"].encode()) in sha for x in triple):
                counts["in_registry"] += 1
                continue
            pool.setdefault(topic,[]).append(triple)
    picked = []
    counts["available_topics"] = len(pool)
    for topic in sorted(pool,key=lambda key:rank("topic",lang,domain,key)):
        candidate = min(pool[topic],key=lambda t:rank("chain",lang,domain,topic,*[x["idx"] for x in t]))
        spellings = {normalized(x["text"]) for x in candidate}
        if (lang,topic) in used or not used.isdisjoint(spellings):
            counts["duplicate"] += 1
            continue
        used.add((lang,topic))
        used.update(spellings)
        picked.append((topic,candidate))
        if len(picked)==n:
            break
    counts["kept"] = len(picked)
    return dict(counts), picked


def row_meta(lang,topic,role,item):
    text = item["text"]
    return dict(key=rank("text",lang,topic,item["idx"]), source_id=item["idx"], role=role,
                topic=topic, lang=lang, origin="human" if role=="human" else "generated",
                text_sha256=hexdigest(text.encode()), prompt_sha256=hexdigest((item["prompt"] or "").encode()),
                words=len(text.split()), chars=len(text), domain=item["data_type"],
                scenario=item["prompt_type"],model=item["model"])


def registry(root):
    data = {}
    inputs, contents = {}, {}
    used = set()
    for lang in ("ru","en"):
        raw,sha = pinned(root,lang)
        topics,old,excluded = exclusions(root,lang)
        by_topic = defaultdict(list)
        for i,x in enumerate(stream_jsonl(raw),1):
            if x["lang"]!=LANGUAGE[lang]:
                continue
            key = str(x["topic_id"])
            ensure(x["topic_id"] is not None and
                   ((x["label"]=="ai" and x["prompt_type"] in PROMPTS) or
                    (x["label"]=="human" and x["prompt_type"] is None)), "Unexpected native label")
            by_topic[key].append(dict(x,idx=i))
        inputs[lang] = dict(raw_sha=sha,excluded=excluded,groups=len(by_topic))
        for locale,domain in PANELS:
            if locale!=lang:
                continue
            name = lang+"-"+domain
            counts, chosen = choose(by_topic,lang,domain,(topics,old),used,N)
            roster = []
            for topic, chain in chosen:
                records = []
                for role,item in zip(ROLES,chain,strict=True):
                    row = row_meta(lang,topic,role,item)
                    ensure(row["key"] not in contents, "Repeated sample")
                    contents[row["key"]] = item["text"]
                    records.append(row)
                h,b,u = chain
                roster.append(dict(topic=topic,parts=records,
                                   model_same=b["model"]==u["model"],
                                   human_also_present=h["text"] in u["prompt"]))
            ensure(roster, "No chains for "+name)
            data[name] = dict(counts=counts,roster=roster)
        del by_topic
    return dict(study=STUDY,seed=SEED,inputs=inputs,panels=data,selection=filehash(Path(__file__))),contents
