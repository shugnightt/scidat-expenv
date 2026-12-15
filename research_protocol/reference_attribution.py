"""Assign an unused document as a negative control for every possible V58 reference."""
import argparse
from collections import defaultdict
from pathlib import Path
import os

import numpy as np

from generation.originality import words
from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read
from .replication import seal, ensure
from .replenishment import audit as check_control
from .workshop import ARMS, EXAMPLE, EXEMPLARS, PARENT, REFRESH, match, registered
from .workshop_audit import audit, counterpart, ID as STUDY
from .writing import stage_info

ID = "reference-attribution-58-v1"
SEED = 2026121558
B = 5000
K = (5,8,10,20,50)
STATS = tuple(f"coverage_{k}" for k in K) + ("has_10","has_50","numbers","number_rate")


def numeric(tokens):
    return {x for x in tokens if x.isdecimal() and len(x)>=2}


def counts(tokens, examples, k):
    """Count positions once per reference, including overlapping runs and repeated sequences."""
    lookup = defaultdict(set)
    for j,seq in enumerate(examples):
        for i in range(len(seq)-k+1):
            lookup[seq[i:i+k]].add(j)
    end = [0]*len(examples)
    seen = [0]*len(examples)
    for i in range(len(tokens)-k+1):
        for j in lookup.get(tokens[i:i+k], ()):
            seen[j] += min(k, i+k-end[j])
            end[j] = i+k
    return seen


def against(tokens, examples, excluded):
    ensure(len(tokens)>0 and all(examples),"Empty response or reference")
    hits = {k: counts(tokens,examples,k) for k in K}
    observed = numeric(tokens)-excluded
    rows = []
    for j,seq in enumerate(examples):
        n = len(observed & numeric(seq))
        rows.append([*[hits[k][j]/len(tokens) for k in K],
                     float(hits[10][j]>0), float(hits[50][j]>0), float(n), n*1000/len(tokens)])
    return np.array(rows,dtype=np.float64),hits


def contrasts(values, draw):
    """Column i is the assigned work of row i. A randomly matched block is a permutation."""
    n = len(values)
    ensure(n>1 and values.shape[:2]==(n,n) and draw.shape[1]==n and
           (np.sort(draw,axis=1)==np.arange(n)).all(), "Wrong assignment support")
    ix = np.arange(n)
    observed = values[ix,ix].sum(axis=0)
    others = (values.sum(axis=(0,1))-observed)/(n-1)
    random = values[ix,draw].sum(axis=1)
    expected = values.sum(axis=(0,1))/n
    ensure(np.allclose(observed-others,(observed-expected)*n/(n-1),rtol=0,atol=1e-10),
           "Wrong reference contrast")
    scores=(random-expected)*n/(n-1)
    return observed,others,scores


def groupings(roles,matched,extra):
    split=defaultdict(list)
    for sid,row in roles.items():
        key=tuple(row[k] for k in ("lang","quintile","role"))
        ensure(key==tuple(extra[matched[sid]][k] for k in ("lang","quintile","role")),"Stratum mismatch")
        split[key].append(sid)
    ensure(len(split)==30 and len(set(matched.values()))==240 and
           all(len(items)==(20 if key[-1]=="train" else 2) for key,items in split.items()),"Incomplete cohort")
    return [(key,sorted(items)) for key,items in sorted(split.items())]


def aggregate(blocks, rows, available):
    rng = np.random.default_rng(SEED)
    parts = defaultdict(list)
    receipts = []
    for key, names in blocks:
        n = len(names)
        perm = np.argsort(rng.random((B,n)),axis=1,kind="stable")
        receipts.append(dict(key=list(key),order=names,draw=hexdigest(perm.astype("<i4").tobytes())))
        z = np.stack([rows[s] for s in names])
        obs,off,mix = contrasts(z,perm)
        for group in ("all",key[0]):
            parts[group].append((n,sum(s in available for s in names),obs,off,mix))
    stats = {}
    for group,entries in parts.items():
        n,ok,total,others,null=[sum(seq) for seq in zip(*entries)]
        ensure(n==(240 if group=="all" else 120),"Unexpected denominator")
        score = (total-others)/n
        table={}
        for i,metric in enumerate(STATS):
            # Diagnostic random assignments include the observed identity among possible permutations.
            vals = null[:,i]/n
            table[metric] = dict(assigned=float(total[i]/n),unshown=float(others[i]/n),
                                gap=float(score[i]),null_quantiles=np.quantile(vals,[.025,.5,.975]).tolist(),
                                draws_at_least=int((vals>=score[i]-1e-12).sum()))
        stats[group] = dict(n=n,available=ok,outcomes=table)
    return stats,receipts


def display(scenario,summary):
    for group,stats in summary.items():
        print(scenario,group,stats["n"],stats["available"])
        for k in ("coverage_10","has_10","coverage_50","numbers"):
            a=stats["outcomes"][k]
            print(k,*[round(a[name],8) for name in ("assigned","unshown","gap")],
                  np.round(a["null_quantiles"],8).tolist(),a["draws_at_least"],flush=True)


def run(root,mode):
    roles,sources,r1 = registered(root,REFRESH)
    examples,refs,r2 = registered(root,EXEMPLARS)
    matched=match(roles,examples)
    ensure(matched==counterpart(roles,examples),"Reference mapping")
    blocks=groupings(roles,matched,examples)
    dest=root/"assessment"/ID
    control=root/"lab/runs"/PARENT/"result"
    run_id=ARMS[EXAMPLE]
    child=root/"lab/runs"/run_id/"result"
    parent=check_control(root,"refresh-base",False)
    ensure(set(parent["documents"])==set(roles) and len(roles)==240 and
           not any(d["reason"] for d in parent["documents"].values()),"Missing control")
    stamp=dict(code=filehash(Path(__file__)),target=r1,exemplars=r2,control=digest(parent),
               parent=PARENT,child=run_id,matched=matched,seed=SEED,draws=B,metrics=list(STATS))
    new={}
    if mode=="final":
        path=root/"assessment"/STUDY/run_id/"final.json"
        study=audit(root,EXAMPLE,True)
        ensure(read(path)==study and study["archive"] and set(study["rows"])==set(roles),"Missing verified audit")
        new=study["rows"]
    old,seen,proof,probes={},{},{},{}
    for key,names in blocks:
        texts=[words(refs[matched[s]]) for s in names]
        for j,s in enumerate(names):
            given = numeric(words(sources[s])) | numeric(words(stage_info(control,s,"summary")[1]["normalized"]))
            draft=words(stage_info(control,s,"article")[1]["normalized"])
            old[s],cov=against(draft,texts,given)
            proof[s]=dict(words=len(draft),total=cov_as_list(cov),assigned=[cov[k][j] for k in K])
            if not new:
                continue
            if new[s]["reason"]:
                probes[s]=dict(reason=new[s]["reason"])
                continue
            body=words(stage_info(child,s,"article")[1]["normalized"])
            seen[s],cov=against(body,texts,given)
            meta=new[s]["scores"]
            ensure(meta["words"]==len(body) and all(meta["example"][str(k)]==cov[k][j] for k in K if k!=5),
                   "Assigned example coverage disagrees")
            probes[s]=dict(words=len(body),total=cov_as_list(cov),assigned=[cov[k][j] for k in K])
    summary,order=aggregate(blocks,old,set(old))
    baseline=dict(stamp=stamp,reference=summary,order=order,checks=proof)
    seal(dest/"baseline.json",baseline)
    display("control",summary)
    if new:
        ensure(seen,"No eligible documents")
        # Paired analysis: if the intervention is unavailable, no pair contributes to either side.
        actual={s:seen.get(s,np.zeros_like(old[s])) for s in old}
        diff={s:seen[s]-old[s] if s in seen else actual[s] for s in old}
        full,runs=aggregate(blocks,actual,set(seen))
        change,other=aggregate(blocks,diff,set(seen))
        ensure(order==runs==other,"Different random assignments")
        result=dict(baseline=filehash(dest/"baseline.json"),release=filehash(path),checks=probes,
                    intervention=full,paired_change=change)
        seal(dest/"final.json",result)
        display("shown",full)
        display("change",change)


def cov_as_list(cov):
    return [cov[k] for k in K]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("baseline","final"))
    args=parser.parse_args()
    base=args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base/"checks/reference-attribution-58-v1.lock"):
        run(base,args.mode)
