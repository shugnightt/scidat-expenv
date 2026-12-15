"""Private generation adapter. Obtain both drafts by recorded article and original SHA."""
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
from string import Formatter

from generation.records import digest
from pipeline.io import hexdigest, read, save
from pipeline.segment_source import open_parent

PARENTS = ("iter042-plain120-v1","iter048-author-repeat120-v1")


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def validate_pair(pair):
    check(pair.get("id")=="scidat-iter056-synthesis120-v1" and pair.get("mode")=="commission"
          and tuple(pair["drafts"])==PARENTS and pair["editor"]=="synthesis"
          and pair["order"]=="alternate-within-language-sha256-v1","Edition identity")
    for stage in ("summary","article"):
        check(set(pair[stage])=={"ru","en"},"Both languages required")
        for form in pair[stage].values():
            check(form["system"].strip(),"Missing system")
            keys = []
            for _,key,spec,conversion in Formatter().parse(form["text"]):
                if key is not None:
                    check(not spec and not conversion,"Formatting modifiers")
                    keys.append(key)
            check(sorted(keys)==(["text"] if stage=="summary" else ["first","second","text","words"]),
                  "One assignment and both drafts required")


def orders(rows):
    out = {}
    check(Counter(x["lang"] for x in rows.values())=={"ru":60,"en":60},"Wrong assigned set")
    for lang in ("ru","en"):
        ids = sorted((i for i in rows if rows[i]["lang"]==lang),
                     key=lambda i:digest(["edition-56",lang,i]))
        out.update({i:j%2 for j,i in enumerate(ids)})
    return out


@lru_cache(maxsize=1)
def dossiers(work):
    files, controls, proof = {}, {}, {}
    manifests = set()
    for pos,key in enumerate(PARENTS):
        with open_parent(work/"exports"/(key+".zip")) as parent:
            check(parent.run_id==key and not parent.conditions["synthetic"],"Wrong draft archive")
            manifests.add(parent.lineage["input_manifest_sha256"])
            proof[key] = parent.lineage
            group = parent.json("cohort.json")
            rows = {r["source_id"]:r for r in group}
            check(len(group)==len(rows)==120 and (not pos or rows.keys()==controls.keys()),"Roster changed")
            for sid,r in rows.items():
                ref = dict(lang=r["lang"],source=r["source_sha256"],group=r["duplicate_group"])
                check(controls.setdefault(sid,ref)==ref and r["status"]=="ok"
                      and r["article_meta"]["finish_reason"]=="stop"
                      and r["article_meta"]["status"]=="complete", "Missing or incompatible draft")
                data = parent.bytes(r["article_path"])
                check(data and hexdigest(data)==r["article_sha256"],"Changed draft")
                files[sid,key] = data.decode("utf-8")
    check(len(manifests)==1, "Different input manifests")
    return controls,orders(controls),proof,files


def current():
    return dossiers(Path(os.environ["SCIDAT_PARENT_WORKSPACE"]).resolve(strict=True))


def composition(source, controls, order, files):
    sid = source["source_id"]
    check(source["lang"]==controls[sid]["lang"] and
          hexdigest(source["text"].encode())==controls[sid]["source"], "Mismatched original")
    a,b = PARENTS if not order[sid] else PARENTS[::-1]
    return files[sid,a],files[sid,b]


def stamp(out):
    controls,order,proof,files = current()
    index = {sid:dict(controls[sid], first=order[sid],
                      drafts={p:hexdigest(files[sid,p].encode()) for p in PARENTS}) for sid in controls}
    path = out.parent/"provenance/edition.json"
    value = dict(parents=proof,orders=index)
    if path.exists():
        check(read(path)==value,"Draft evidence changed")
    else:
        save(path,value)


def messages_for(template, stage, source, summary):
    form = template[source["lang"]]
    if stage=="summary":
        check(summary is None,"Unexpected material")
        body = form["text"].format(text=source["text"])
    else:
        check(stage=="article" and summary and summary.strip(),"Editing needs an assignment")
        controls,order,_,files = current()
        a,b = composition(source,controls,order,files)
        body = form["text"].format(text=summary,first=a,second=b,words=len(source["text"].split()))
    return [dict(role="system",content=form["system"]),dict(role="user",content=body)]
