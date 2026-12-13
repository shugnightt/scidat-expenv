"""Verify the single first-stage intervention and compare against existing blinded reads."""
import argparse
from pathlib import Path
import os

from generation.records import read_record
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.segment_source import open_parent
from .paired_panel import verify_wire
from .purpose_reader import RUNS, STUDY, PILOT
from .purpose_outcomes import compare, CHECKS
from .replication import seal, ensure
from .writing import stage_info

EVIDENCE, = RUNS["evidence"]


def wire(root,final):
    base = root/"lab/runs"
    old = base/PILOT/"result"
    new = base/EVIDENCE/"result"
    plans = []
    result = {}
    for folder in (old,new):
        name = folder.parent.name
        snap = read_record(folder/"generation/snapshot.json")
        plans.append(snap)
        paths = ("generation/snapshot.json","cohort.json","conditions.json","input/manifest.json")
        result[name] = {key:filehash(folder/key) for key in paths}
        if final:
            with open_parent(root/"lab/exports"/(name+".zip")) as parent:
                ensure(parent.run_id==name and all(parent.files[k]["sha256"]==v for k,v in result[name].items()),
                       "Changed final archive")
                result[name]["parent"] = parent.lineage
        ensure(not snap["synthetic"] and snap["config"]==read(folder/"conditions.json")["settings"]["generation"],
               "Invalid generation identity")
    a,b = plans
    ensure(a["config"]==b["config"] and a["pair"]["summary"]!=b["pair"]["summary"]
           and all(a["pair"][k]==b["pair"][k] for k in ("article","delivery","mode"))
           and b["pair"]["summary"]==read(Path(__file__).with_name("evidence.json"))
           and result[PILOT]["input/manifest.json"]==result[EVIDENCE]["input/manifest.json"],
           "Independent variable differs from plan")
    expected = {r["source_id"]:r for r in read(old/"cohort.json")}
    rows = read(new/"cohort.json")
    ensure(len({r["source_id"] for r in rows})==len(rows)==len(expected)==60, "Invalid roster")
    omitted = {}
    for row in rows:
        sid = row["source_id"]
        ensure(row["source_sha256"]==expected[sid]["source_sha256"] and row["lang"]==expected[sid]["lang"],
               "Parent mismatch")
        if row["status"]!="ok":
            ensure(row["status"]=="excluded" and row["reason"],"Unknown incomplete response")
            omitted[sid]=row["reason"]
            continue
        human,generated = [new.joinpath(*safe_parts(row[k+"_path"])).read_bytes().decode()
                           for k in ("source","article")]
        ensure(hexdigest(human.encode())==row["source_sha256"] and
               hexdigest(generated.encode())==row["article_sha256"],"Inconsistent paired texts")
        verify_wire(new,b,row,human,generated)
        for stage in ("summary","article"):
            prior = stage_info(old,sid,stage)[0]["payload"]
            now = stage_info(new,sid,stage)[0]["payload"]
            def config(obj):
                return {k:v for k,v in obj.items() if k!="messages"}
            ensure(config(now)==config(prior),"Transport drift")
    print("wire",len(rows)-len(omitted),"incomplete",omitted,flush=True)
    return dict(versions=result,omitted=omitted)


def compare_reads(root,final):
    base = root/"reviews"/STUDY
    records = []
    checks = {}
    for panel, name in (("development",PILOT),("evidence",EVIDENCE)):
        folder = base/panel
        plan = read(folder/"plan.json")
        name_result = "final.json" if final else "provisional.json"
        report = read(folder/name_result)
        ensure(report["plan"]==filehash(folder/"plan.json") and report["final"]==final and
               plan["panel"]==report["panel"]==panel,"Reader plan mismatch")
        checks[name]=filehash(folder/name_result)
        records.append((plan,report["arms"][name]["main"]))
    a,b = [x[0] for x in records]
    ensure(all(a[k]==b[k] for k in ("assigned","template","reader","deadline")),"Different reading method")
    left,right = [x[1] for x in records]
    common = set(left)&set(right)
    ensure(all(left[k]["flip"]==right[k]["flip"] for k in common),"Reader order mismatch")
    result = dict(reports=checks,scope={})
    for language in ("all","ru","en"):
        ids = sorted(k for k,v in a["assigned"].items() if language=="all" or v["lang"]==language)
        summary = compare(ids,left,right)
        for key in CHECKS:
            change = summary[key]
            if not change["n"]:
                continue
            gap = len(ids)-change["n"]
            change["unresolved"] = gap
            for outcome in ("same","together","gap_g"):
                x = change[outcome]
                gain = x["increase"]-x["decrease"]
                x["bounds_all"] = [(gain-gap)/len(ids),(gain+gap)/len(ids)]
        result["scope"][language]=summary
        print(language,summary["strict"],flush=True)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--reads",action="store_true")
    parser.add_argument("--archives",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    study = root/"assessment/brief-evidence-v1"
    with lock(study/".lock"):
        report = wire(root,args.archives)
        report["code"]=filehash(Path(__file__))
        if args.reads:
            report["review"]=compare_reads(root,args.archives)
        name = ("reads" if args.reads else "wire")+("-final" if args.archives else "-preliminary")
        seal(study/(name+".json"),report)
