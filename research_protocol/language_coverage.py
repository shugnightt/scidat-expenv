"""Descriptive release coverage and an independent audit of within-intake wins.

Complement the common rosters. For each cell start with all official RU from
one release and EN from the other. Balance once and preserve that roster.
Never claim a method effect from changing the contributing articles.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import numpy as np

from pipeline.io import filehash, read
from .assessment import ensure
from .independent_primary import scalar
from .language_grid import KEYS, VERSION, check, native, restrict
from .paired_grid import members, verify_group
from .replication import seal
from .uncertainty import load

ID = "whole-language-coverage-16-v1"


def prepare(root, meta):
    rows, masks = {}, {}
    signatures = set()
    for name in meta["releases"]:
        data, info = load(root/"assessment"/name/"whole")
        ensure(meta["observation_hashes"][name] == info["observations_sha256"], "Source change")
        parents, spec = members(root,[name])
        verify_group([data],parents,"whole",spec["signature"])
        signatures.add(spec["signature"])
        masks[name] = parents
        rows[name] = {(r["pair_id"],r["origin"]):r for r in data}
    ensure(len(signatures)==1, "Different protocols")
    return rows, masks


def row(ru, rows, masks, meta):
    out, roster = [], {}
    for j,en in enumerate(rows):
        parents = restrict(masks[ru],masks[en])
        ensure(len(parents) == 2*min(meta["releases"][ru]["RU"][0],meta["releases"][en]["EN"][0]),
               "Balance changed")
        sample = [rows[ru if p["lang"]=="ru" else en][p["source_id"],orig]
                  for p in parents for orig in ("human","generated")]
        v = native(sample)
        if ru == en:
            check(v,meta["releases"][ru]["ALL"])
        if ru==en or j%7==0:
            s = scalar(sample)
            check(v[1:],[s[k] for k in KEYS])
        roster[en] = [p["source_id"] for p in parents]
        out.append(dict(ru=ru,en=en,scores=v))
    print("verified row",ru,len(out),flush=True)
    return out,roster


def audit(folder, meta):
    tables = {}
    for tag,b in meta["blocks"].items():
        if len(set(tag.split("_")))!=1:
            continue
        path = folder/(tag+".npz")
        ensure(b["draws"]==filehash(path),"Draw hash")
        with np.load(path) as ar:
            data = np.abs(ar["values"])
        pairs = [(r["ru"],r["en"]) for r in b["cells"]]
        base = pairs.index(tuple(b["reference"]))
        idx = [pairs.index((a,a)) for a in dict.fromkeys(r for r,e in pairs)]
        ensure(data.shape==(len(pairs),meta["repeats"]+1,5), "Shape")
        summaries = []
        diagonal = np.min(data[idx],axis=0)
        for i,(r,e) in enumerate(pairs):
            a,c = [pairs.index((m,m)) for m in (r,e)]
            record = {}
            for mode,t in (("fixed",0),("adaptive",3),("own",4)):
                cols=[t,1,2]
                z = data[i][:,cols]
                gap = np.minimum(data[a][:,cols],data[c][:,cols])-z
                ctrl = data[base][:,cols]-z
                expected = b["cells"][i][mode]
                if a!=c:
                    ensure(int((gap[1:]>0).all(1).sum())==expected["both"],"Both tally")
                ensure(int((ctrl[1:]>0).all(1).sum())==expected["joint"],"Baseline tally")
                d = diagonal[:,cols]-z
                record[mode] = [int((edges[1:]>1e-12).all(1).sum()) for edges in (ctrl,gap,d)]
                if mode=="fixed":
                    record["both_point"]=bool((gap[0]>1e-12).all())
                    record["all_point"]=bool((d[0]>1e-12).all())
            summaries.append(record)
        tables[tag] = summaries
    return tables


def main(root,mode):
    base=root/"assessment"/VERSION
    dest=root/"assessment"/ID
    dest.mkdir(exist_ok=True)
    if mode=="coverage":
        meta=read(base/"input.json")
        rows,masks=prepare(root,meta)
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs=[pool.submit(row,r,rows,masks,meta) for r in rows]
            results,rosters=zip(*(job.result() for job in jobs))
        seal(dest/"rosters.json",dict(zip(rows,rosters)))
        seal(dest/"scores.json",dict(cells=[c for cs in results for c in cs],
             source=filehash(base/"input.json"), code=filehash(Path(__file__)),
             roster=filehash(dest/"rosters.json")))
        print("coverage ready",len(rows)**2,flush=True)
    else:
        source=base/"language-grid-16.json"
        meta=read(source)
        extra=read(dest/"scores.json")
        ensure(extra["code"] == filehash(Path(__file__)) and extra["source"]==filehash(base/"input.json")
               and extra["roster"]==filehash(dest/"rosters.json"),"Coverage drift")
        check_plan = read(base/"input.json")
        ensure(all(meta[k]==v for k,v in check_plan.items()),"Different studies")
        audit_data = audit(base,meta)
        target=dest/"language-grid-16.json"
        seal(target,dict(meta,coverage=extra,grid_hash=filehash(source),audit=audit_data))
        print("all verified",len(extra["cells"]),len(audit_data),target.stat().st_size,filehash(target))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("mode",choices=("coverage","audit"))
    args=cli.parse_args()
    os.umask(0o077)
    main(args.root.resolve(strict=True),args.mode)
