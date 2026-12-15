"""A lower bound for the actual median of hashed KL alignments on a fixed human panel."""
import argparse
from hashlib import sha256
import math
import os
from pathlib import Path

import numpy as np

from measurement.statistics import index_shuffle
from pipeline.io import canonical, filehash, lock, read
from .domain_support import VERSION
from .paired_grid import members
from .replication import ensure, seal
from .uncertainty import load

STUDY = "median-floor-58-v1"
SCOPES = ("replicate-38-v1","edition56-v1","refresh52-v1","outline53-v1","serial57-v1",
          "reference58-v1","refereed59-v1")
EPS = 1e-10


def relaxation(x):
    """Bound squared norm of any mean of half the rows by the centred spectral norm."""
    mean = x.mean(axis=0)
    z = x-mean
    size = len(x)
    # A half-sample weight vector minus the uniform vector has norm 1/sqrt(size).
    radius = 1/math.sqrt(size)
    op = np.linalg.norm(z,ord=2)
    plain = (np.linalg.norm(mean)+radius*op)**2
    # Tighter quadratic bound. Maximize the linear term over all half-samples exactly.
    b = z@mean
    cross = np.sort(b)[size//2:].mean()
    improved = mean@mean + 2*cross + (op*radius)**2
    ensure(0<=improved+1e-12 and improved<=plain+1e-10,"Inconsistent norm bounds")
    return float(plain),float(max(0.,improved))


def bound(p):
    """Each row is the same normalized human vector in the column coordinates of G."""
    p=np.asarray(p,dtype=float)
    ensure(p.ndim==2 and len(p)>=2 and len(p)%2==0 and p.shape[1]>=2 and
           (p>0).all() and np.isfinite(p).all() and abs(p[0].sum()-1)<1e-12 and
           np.array_equal(np.sort(p,axis=1),np.broadcast_to(np.sort(p[0]),p.shape)),
           "Need positive permutations of equal mass")
    n=p.shape[1]
    ref=float(np.sum(p[0]*np.log(n*p[0])))
    # Jensen gives KL(m||uniform) <= log(1+chi^2(m||uniform)).
    x=(n*p-1)/math.sqrt(n)
    plain,tight=relaxation(x)
    # Independent stronger Taylor bound. For t>0, (t log t-t+1)/(t-1)^2 is decreasing.
    # Integral remainder: integral_0^1 (1-s)/(1+s(t-1)) ds.
    a=np.sort(n*p,axis=0)[:len(p)//2].mean(axis=0)
    weights=np.ones_like(a)
    safe=np.abs(a-1)>1e-4
    weights[safe]=(a[safe]*np.log(a[safe])-a[safe]+1)/(a[safe]-1)**2
    ensure(np.all((weights>0)&(weights<=1+1e-10)),"Invalid Taylor envelope")
    _,quad=relaxation(x*np.sqrt(weights))
    def guarded(loss):
        return max(0.,ref-loss-1e-9)
    return dict(uniform=max(0.,ref),jensen=guarded(math.log1p(plain)),
                centered=guarded(math.log1p(tight)),quadratic=guarded(quad),
                floor=guarded(min(quad,math.log1p(tight))))


def arrange(rows):
    ensure(len({r["lang"] for r in rows})==1 and all(r["shuffle"] is not None for r in rows),
           "Use one complete language")
    lang=rows[0]["lang"]
    mass={}
    for side in ("human","generated"):
        seq=[r for r in rows if r["origin"]==side]
        vals={(r["source_id"],r.get("occurrence",0)):r["shuffle"]+EPS for r in seq}
        ensure(len(seq)==len(vals) and all(0<=v-EPS<=2 for v in vals.values()),"Missing side")
        total=math.fsum(vals.values())
        mass[side]={k:v/total for k,v in vals.items()}
    keys=sorted(mass["human"])
    ensure(keys==sorted(mass["generated"]),"Unmatched sources")
    index={k:i for i,k in enumerate(keys)}
    p=np.empty((128,len(keys)))
    q=np.asarray([mass["generated"][k] for k in keys])
    replay=index_shuffle(rows,seed=42,alignments=128,epsilon=EPS)
    for j in range(len(p)):
        orders=[]
        for side in ("human","generated"):
            def rank(key):
                return sha256(canonical([j,42,lang,key[0],side,key[1]])).digest(),key
            orders.append(sorted(keys,key=rank))
        receipt=sha256(canonical([[[(lang,*k) for k in row] for row in orders]])).hexdigest()
        ensure(receipt==replay["alignments"][j]["order_sha256"],"Order mismatch")
        for a,b in zip(*orders,strict=True):
            p[j,index[b]]=mass["human"][a]
    score=(p*np.log(p/q)).sum(axis=1)
    ensure(np.allclose(score,[r["value"] for r in replay["alignments"]],rtol=0,atol=2e-12) and
           abs(float(np.median(score))-replay["value"])<2e-12,"Invalid replay")
    return p,q,float(replay["value"])


def report(root,study):
    area=root/"assessment"/VERSION
    folder=area/study
    plan=read(folder/"plan.json")
    saved=read(folder/"report.json")
    first=plan["names"][0]
    ensure(saved["plan"]==filehash(folder/"plan.json") and plan["group"]==study,"Plan drift")
    chosen,table=members(root,plan["names"])
    n=plan["n"]
    info=dict(plan=saved["plan"],source=filehash(folder/"report.json"),n=n,arms=plan["names"],
              code=filehash(Path(__file__)),results={},observations=table["arms"][first]["observations"])
    for lang in ("ru","en"):
        control=saved["science"][lang]
        ensure(control==read(folder/(lang+".json")),"Science mismatch")
        sub=area/"cache"/str(n)/lang/"subset"
        ensure(control["subset"]["draws"]==filehash(sub/"summary.json") and
               read(sub/"summary.json")["draws_sha256"]==filehash(sub/"draws.npz"),"Unverified science draws")
        with np.load(sub/"draws.npz",allow_pickle=False) as arrays:
            ref=arrays["kl_shuffle"]
        ensure(ref.shape==(5000,) and np.isfinite(ref).all(),"Wrong domain draws")
        ids={r["source_id"] for r in chosen if r["lang"]==lang}
        ensure(len(ids)==n, "Different matched size")
        estimates={}
        same_h=None
        for name in plan["names"]:
            records,src=load(root/"assessment"/name/"whole")
            rows=[r for r in records if r["source_id"] in ids]
            ensure(len(rows)==2*n and src["observations_sha256"]==table["arms"][name]["observations"],"Panel drift")
            p,q,actual=arrange(rows)
            saved_value=control["subset"]["methods"][name]["values"]["kl_shuffle"]
            ensure(abs(actual-saved_value)<1e-12,"Official value changed")
            if same_h is None:
                same_h=p
                base=bound(p)
            ensure(np.array_equal(same_h,p) and actual>=base["floor"],"Human data changed or bound failed")
            estimates[name]=actual
        possible=int((ref>base["floor"]).sum())
        item=dict(bounds=base,scores=estimates,external=np.quantile(ref,[0,.025,.5,.975,1]).tolist(),
                  reference=control["point"]["kl_shuffle"],possible=possible,draws=control["subset"]["draws"])
        info["results"][lang]=item
        print(study,lang,n,"official",*[round(v,7) for v in estimates.values()],
              "uniform and bounds",*[round(v,7) for v in base.values()],"external",
              *np.round(item["external"],7).tolist(),"possible",possible,flush=True)
    seal(root/"assessment"/STUDY/(study+".json"),info)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("studies",choices=SCOPES,nargs="+")
    args=cli.parse_args()
    base=args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base/"checks/median-floor-58.lock"):
        for name in args.studies:
            report(base,name)
