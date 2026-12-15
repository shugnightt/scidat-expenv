"""Assembly from a frozen parent with only the registered material visible to each role."""
from functools import lru_cache
import os
from pathlib import Path

from pipeline.io import filehash, hexdigest, read, save
from pipeline.segment_source import open_parent
from research_protocol.fresh_input import EXEMPLARS, REFRESH
from research_protocol.workshop import EXAMPLE, PARENT, REVIEW, check, match, proposal, registered
from research_protocol.writing import stage_info


def validate_pair(pair):
    check(pair["route"] in (EXAMPLE,REVIEW) and pair==proposal(pair["route"]),"Different assignment")


@lru_cache(maxsize=2)
def dossier(root,mode):
    roles,_,target = registered(root,REFRESH)
    proof = dict(route=mode,assignments={},targets=target)
    index,files = {},{}
    if mode==EXAMPLE:
        examples,docs,proof["exemplars"] = registered(root,EXEMPLARS)
        index = match(roles,examples)
    work = root/"lab"
    base = work/"runs"/PARENT/"result"
    with open_parent(work/"exports"/(PARENT+".zip")) as p:
        check(p.run_id==PARENT and not p.conditions["synthetic"] and
              p.lineage["input_manifest_sha256"]==target["manifest_sha256"],"Wrong parent archive")
        proof["parent"] = p.lineage
        for row in p.json("cohort.json"):
            sid = row["source_id"]
            check(sid not in files and row["status"]=="ok" and row["source_sha256"]==roles[sid]["h"]
                  and row["lang"]==roles[sid]["lang"],"Wrong draft")
            stamp = dict(role=roles[sid],h=row["source_sha256"])
            if mode==EXAMPLE:
                k = index[sid]
                stamp.update(reference=k,sha=examples[k]["h"])
                files[sid] = dict(example=docs[k])
                check(hexdigest(docs[k].encode())==stamp["sha"],"Changed example")
            else:
                folder = base/"generation/documents"/hexdigest(sid.encode())/"summary"
                for f in folder.glob("*.json"):
                    check(p.files[f.relative_to(base).as_posix()]["sha256"]==filehash(f),"Changed task")
                task = stage_info(base,sid,"summary")[1]["normalized"]
                g = p.bytes(row["article_path"])
                check(task and g and hexdigest(g)==row["article_sha256"],"Changed draft")
                stamp.update(brief=hexdigest(task.encode()),draft=hexdigest(g))
                files[sid] = dict(brief=task,draft=g.decode())
            proof["assignments"][sid] = stamp
    check(files.keys()==roles.keys(),"Partial parent")
    return proof,files


def current(mode):
    lab = Path(os.environ["SCIDAT_PARENT_WORKSPACE"]).resolve(strict=True)
    check(lab.name=="lab","Missing lab workspace")
    return dossier(lab.parent,mode)


def stamp(out,pair):
    validate_pair(pair)
    proof,_ = current(pair["route"])
    where = out.parent/"provenance/workshop.json"
    if where.exists():
        check(read(where)==proof,"Different inputs")
    else:
        save(where,proof)


def messages_for(template,stage,source,summary=None):
    f = template[source["lang"]]
    if stage=="summary":
        check(summary is None,"Unexpected material")
        text = source["text"]
    else:
        check(stage=="article" and summary and summary.strip(),"Missing brief or report")
        text = summary
    args = dict(text=text,words=len(source["text"].split()))
    if "{example}" in f["text"] or "{draft}" in f["text"]:
        mode = EXAMPLE if "{example}" in f["text"] else REVIEW
        proof,files = current(mode)
        sid = source["source_id"]
        row = proof["assignments"][sid]
        check(hexdigest(source["text"].encode())==row["h"] and row["role"]["lang"]==source["lang"],
              "Different target")
        args.update(files[sid])
    return [dict(role="system",content=f["system"]),dict(role="user",content=f["text"].format(**args))]
