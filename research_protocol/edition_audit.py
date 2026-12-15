"""Audit both independently completed parent runs and the one editorial request per source."""
import argparse
from collections import Counter
import os
from pathlib import Path

from generation.protocol import source_inventory
from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from .edition import NAME, MODE, PANEL, PARENT, REPEAT, CONTROL, proposal, valid_writer
from .fixed_briefs import ID as SECOND, audit as second
from .prospective import AUDIT as FIRST, outcome
from .replication import seal, ensure
from .stage_trial import prior_bytes
from .writer_trial import history, expected_form
from .writing import stage_info

ID = "edition-56-v1"


def verify_design(root,sources,cfg,pair,render=False):
    a,b = PARENT,REPEAT
    arm = {n:root/"lab/runs"/n/"result" for n in (a,b)}
    proofs = {a:read(root/"assessment"/FIRST/a/"final.json"),
              b:read(root/"assessment"/SECOND/CONTROL/"final.json")}
    # Revalidate the fixed-brief and original runs, including their full request histories.
    ensure(second(root,CONTROL,True)==proofs[b] and proofs[b]["parent"]==digest(proofs[a]),
           "Unverified draft controls")
    snaps = {n:read_record(base/"generation/snapshot.json") for n,base in arm.items()}
    plan = read(root/"checks"/(PANEL+".json"))
    ensure(all(not s["synthetic"] and s["sources"]==source_inventory(sources) and cfg==s["config"]
               for s in snaps.values()) and pair==proposal() and valid_writer(pair,snaps[a]["pair"])
           and cfg["concurrency"]==20 and cfg["seed"]==42 and len(sources)==120, "Different task or settings")
    prior = {}
    evidence = dict(parents={},orders={})
    for n,base in arm.items():
        prior[n] = {r["source_id"]:r for r in read(base/"cohort.json")}
        with open_parent(root/"lab/exports"/(n+".zip")) as package:
            ensure(len(prior[n])==120 and package.lineage==proofs[n]["archive"]
                   and package.lineage["input_manifest_sha256"]==plan["manifest_sha256"]
                   and not package.conditions["synthetic"] and package.run_id==n
                   and all(package.files[name]["sha256"]==filehash(base/name) for name in package.files
                           if name.startswith(("corpus/","generation/documents/"))), "Wrong release files")
            evidence["parents"][n] = package.lineage
    positions = {}
    for lang in ("ru","en"):
        ids = [s["source_id"] for s in sources if s["lang"]==lang]
        ensure(len(ids)==60,"Language population changed")
        positions.update({sid:j%2 for j,sid in enumerate(sorted(
            ids,key=lambda sid:digest(["edition-56",lang,sid])))})
    invitations = {}
    for src in sources:
        lang,sid = src["lang"],src["source_id"]
        hashes,drafts = {},[]
        first,note = stage_info(arm[a],sid,"summary")
        brief = note["normalized"]
        original = first["payload"]
        ensure(original==expected_form(cfg,pair["summary"],src) and
               stage_info(arm[b],sid,"summary")== (first,note), "Different assignment")
        for n in (a,b):
            r = prior[n][sid]
            req,resp = stage_info(arm[n],sid,"article")
            data = resp["normalized"]
            ensure(r["source_sha256"]==src["sha256"]==hexdigest(src["text"].encode())
                   and r["status"]=="ok" and r["lang"]==lang and src["duplicate_group"]==r["duplicate_group"]
                   and req["payload"]==expected_form(cfg,snaps[a]["pair"]["article"],src,brief)
                   and resp["meta"]==r["article_meta"] and not outcome("article",resp)
                   and data.encode()==arm[n].joinpath(*safe_parts(r["article_path"])).read_bytes()
                   and hexdigest(data.encode())==r["article_sha256"],"Wrong draft")
            drafts.append(data)
            hashes[n] = r["article_sha256"]
        if positions[sid]:
            drafts.reverse()
        evidence["orders"][sid] = dict(lang=lang,source=src["sha256"],group=src["duplicate_group"],
                                       first=positions[sid],drafts=hashes)
        form = pair["article"][lang]
        user = form["text"].format(text=brief,first=drafts[0],second=drafts[1],words=len(src["text"].split()))
        expected = dict(req["payload"],messages=[dict(role="system",content=form["system"]),
                                                dict(role="user",content=user)])
        ensure(user.startswith(brief) and src["text"] not in user
               and user.endswith(pair["delivery"][lang]),"Unexpected editorial input")
        if render:
            from generation.protocol import request
            ensure(request(cfg,pair["summary"],"summary",src)==original and
                   request(cfg,pair["article"],"article",src,brief)==expected,"Different payload")
        invitations[sid] = digest(expected)
    return dict(control_files={n:digest(r) for n,r in proofs.items()},editorial_proof=digest(evidence),
                invitations=invitations, reused=120)

def audit(root,archived):
    base = root/"lab/runs"/NAME/"result"
    parent = root/"lab/runs"/PARENT/"result"
    prior_bytes(base,parent,PARENT)
    snap = read_record(base/"generation/snapshot.json")
    cfg,pair = snap["config"],snap["pair"]
    _,sources = sources_from(base/"input")
    prereg = read(root/"checks"/(NAME+"-preflight.json"))
    design = verify_design(root,sources,cfg,pair)
    ensure(all(prereg[k]==v for k,v in design.items())
           and prereg["mode"]==MODE and prereg["checked_inputs"]==120 and not snap["synthetic"]
           and prereg["pair"]==digest(pair)==snap["pair_sha256"] and snap["sources"]==source_inventory(sources)
           and prereg["panel_sha256"]==filehash(base/"input/manifest.json")==filehash(parent/"input/manifest.json")
           and digest(read(base/"provenance/edition.json"))==design["editorial_proof"]
           and read(base/"conditions.json")["settings"]["generation"]==cfg,"Unregistered execution")
    rows = read(base/"cohort.json")
    old = {r["source_id"]:r for r in read(parent/"cohort.json")}
    docs = base/"generation/documents"
    ensure({f.name for f in docs.iterdir()}=={hexdigest(i.encode()) for i in old},"Unexpected job")
    answers,counts,loss = {},Counter(),Counter()
    for src,row in zip(sources,rows,strict=True):
        sid = src["source_id"]
        ensure(row["source_id"]==sid and row["prompts_version"]==pair["id"] and
               all(row[k]==old[sid][k] for k in ("source_sha256","duplicate_group","lang","summary_meta",
                                                  "summary_screening","summary_chars")),
               "Source, assignment or eligibility changed")
        req0,trials0 = history(base,snap,sid,"summary")
        original = stage_info(parent,sid,"summary")
        ensure(not trials0 and stage_info(base,sid,"summary")==original and
               req0["payload"]==original[0]["payload"],"Assignment regenerated")
        req,trials = history(base,snap,sid,"article")
        ensure(trials and all(t["error"]["retryable"] for t in trials[:-1])
               and design["invitations"][sid]==digest(req["payload"]),"Editorial request changed")
        ans = trials[-1]["response"]
        normalized = " ".join(ans["raw"].split())
        why = outcome("article",ans)
        ensure(ans["normalized"]==normalized and ans["meta"]==row["article_meta"] and
               len(normalized)==row["generated_chars"] and row["reason"]==why and
               row["status"]==("excluded" if why else "ok"),"Outcome mismatch")
        if why:
            loss[why]+=1
            ensure(row["article_sha256"] is None and row["article_path"] is None,"Excluded body")
        else:
            body = base.joinpath(*safe_parts(row["article_path"])).read_bytes()
            ensure(body==normalized.encode() and hexdigest(body)==row["article_sha256"],"Article body")
        counts.update(t["state"] for t in trials)
        answers[sid] = dict(trials=digest(trials),article=row["article_sha256"])
    data = dict(name=NAME,mode=MODE,answers=answers,plan=digest(prereg),implementation=filehash(Path(__file__)),
                attempts=dict(counts),lost=dict(loss),cohort=filehash(base/"cohort.json"),snapshot=digest(snap))
    if archived:
        with open_parent(root/"lab/exports"/(NAME+".zip")) as package:
            ensure(package.run_id==NAME and not package.conditions["synthetic"] and
                   all(filehash(base/f)==package.files[f]["sha256"] for f in
                       ("cohort.json","conditions.json","input/manifest.json","generation/snapshot.json",
                        "provenance/edition.json")), "Unlinked release")
            data["archive"]=package.lineage
    return data


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=[MODE])
    parser.add_argument("--archives",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    target = root/"assessment"/ID
    os.umask(0o077)
    with lock(target/".lock"):
        data = audit(root,args.archives)
        if args.archives and (target/"preliminary.json").exists():
            ensure({k:v for k,v in data.items() if k!="archive"}==read(target/"preliminary.json"),
                   "Preliminary cohort changed")
        seal(target/("final.json" if args.archives else "preliminary.json"),data)
        print(data["name"],data["attempts"],data["lost"],"archived",args.archives)
