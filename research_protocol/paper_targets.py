"""Descriptive comparison only, preserving the paper's rounding and the denominator choice."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np

from pipeline.io import filehash, identifier, lock, read
from .compare_registry import matrix, triple
from .panel import ensure
from .replication import seal

# Gritsai et al. 2410.14677v3, section 7 explicitly discards TTS for the first three.
# Table 3 also underlines AuTex23 Eng. Report sensitivity without that row.
SOURCE = Path(__file__).resolve().parents[1]/"research_reproduction/references/table3.csv"
SHORT = ("ruatd","autex23-esp","tweepfake")
KEYS = ("kl_tts","delta_shift","kl_shuffle")


def table():
    with SOURCE.open(encoding="utf-8-sig") as file:
        rows=list(csv.DictReader(file))
    ensure(len(rows)==18 and len({r["dataset"] for r in rows})==18,"Published table")
    flagged={r["dataset"] for r in rows if r["kl_tts_style"] in ("underline","dash")}
    ensure(flagged==set(SHORT)|{"autex23-eng"},"Printed flags")
    return {r["dataset"]:[float(r[k]) for k in KEYS] for r in rows if r["dataset"] not in SHORT}


def distribution(ours,ref):
    valid=np.isfinite(ours).all(1)
    n=valid.sum()
    wins=(ours[valid,None,:]<ref[None,:,:]).all(axis=2)
    counts=wins.sum(axis=1)
    return dict(valid=int(n),total=len(valid),each=wins.sum(0).tolist(),
                at_least_half_plus_one=int(np.sum(counts>len(ref)//2)),all=int(np.sum(counts==len(ref))),
                histogram=np.bincount(counts,minlength=len(ref)+1).tolist(),
                percentiles=np.quantile(counts,[.025,.5,.975]).tolist() if n else [])


def evaluate(refs,point,draws):
    ref=np.array(list(refs.values()))
    ours=np.array(point,dtype=float)
    ensure(np.isfinite(ours).all(),"Undefined SciDat metric")
    improved=ours<ref
    wins=improved.all(1)
    result=dict(n=len(refs),rows=list(refs),wins=[k for k,t in zip(refs,wins,strict=True) if t],
                individual=improved.sum(0).tolist(),margins=(ref-ours).tolist(),
                below_every_rounding=int((ours<ref-.0005).all(1).sum()),
                possible_rounding=int((ours<ref+.0005).all(1).sum()),
                fixed=distribution(draws[0],ref),adaptive=distribution(draws[1],ref))
    return result


def compare(root,study,fmt):
    refs=table()
    compact={k:v for k,v in refs.items() if k!="autex23-eng"}
    base=root/"assessment/uncertainty"/identifier(study)/fmt
    result=dict(paper="https://arxiv.org/html/2410.14677v3#S5",table=filehash(SOURCE),
                code=filehash(Path(__file__)),study=study,format=fmt,scopes={})
    for scope in ("ALL","RU","EN"):
        data=read(base/scope/"summary.json")
        ensure(data["scope"]==scope and data["fmt"]==fmt,"Incorrect study scope or format")
        entry=result["scopes"][scope]=dict(summary=filehash(base/scope/"summary.json"),
                                          parents=len(data["parents"]),arms={})
        for i,name in enumerate(data["names"]):
            point=triple(data["arms"][name]["point"])
            matrices=[matrix(base/scope,str(i)+"_",adaptive=a) for a in (False,True)]
            full=evaluate(refs,point,matrices)
            alternate=evaluate(compact,point,matrices)
            entry["arms"][name]=dict(trio=point,section7=full,without_underlined=alternate)
            print(fmt,scope,name,"point",len(full["wins"]), "of",full["n"],"per",full["individual"],
                  "floor",full["below_every_rounding"], "of14",len(alternate["wins"]),
                  "majority",*[full[k]["at_least_half_plus_one"] for k in ("fixed","adaptive")],
                  "of",full["fixed"]["valid"],"q",full["fixed"]["percentiles"],flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("study")
    parser.add_argument("format",choices=("whole","segments"))
    opt=parser.parse_args()
    root=opt.root.resolve(strict=True)
    os.umask(0o077)
    folder=root/"assessment/paper-tables-v1"/identifier(opt.study)
    with lock(folder/".lock"):
        seal(folder/(opt.format+".json"),compare(root,opt.study,opt.format))
