"""Replay the two-sided scientific bootstrap for the fixed-schedule median bound."""
import argparse
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import make_schedule, ORIGINS
from pipeline.io import filehash, hexdigest, lock, read
from . import joint_support as joint
from .domain_support import VERSION
from .median_floor import EPS, SCOPES, STUDY, arrange, bound, report
from .replication import seal, ensure

HERE="resampled-median-floor-58-v1"


def prepare(rows,weights):
    prepared={}
    for side in ORIGINS:
        ids=sorted((i for i,r in enumerate(rows) if r["origin"]==side),key=lambda i:rows[i]["source_id"])
        data=[rows[i] for i in ids]
        counts=weights[:,ids]
        sched=make_schedule(data,counts.max(axis=0),side)
        prepared[side]=data,counts,sched
    a,b=(prepared[s] for s in ORIGINS)
    ensure(np.array_equal(a[1],b[1]) and [r["source_id"] for r in a[0]]==[r["source_id"] for r in b[0]]
           and (a[1].sum(axis=1)==len(a[0])).all(),"Incomplete paired draws")
    return prepared


def arrays(z,i,verify=False):
    ranks=[]
    explicit=[]
    for side in ORIGINS:
        data,weights,sched=z[side]
        mult=weights[i]
        take=mult[sched["documents"]]>sched["copies"]
        order=sched["order"]
        selected=order[take[order]].reshape(128,len(data))
        ranks.append(selected)
        m=sched["values"][take]+EPS
        if side=="human":
            h=(sched["values"][selected]+EPS)/m.sum()
        else:
            q=m/m.sum()
        if verify:
            explicit.extend(dict(row,occurrence=j) for row,num in zip(data,mult,strict=True) for j in range(num))
    p=np.take_along_axis(h,np.argsort(ranks[1],axis=1),axis=1)
    if verify:
        x,y,_=arrange(explicit)
        ensure(np.allclose(x,p,rtol=0,atol=2e-15) and np.allclose(y,q,rtol=0,atol=2e-15),
               "Hash-order mismatch on repeated parents")
    return p,q,float(np.median((p*np.log(p/q)).sum(axis=1)))


def digest(x):
    return hexdigest(np.asarray(x,dtype="<f8").tobytes())


def study(root,tag):
    report(root,tag)
    folder=root/"assessment"
    fixed=folder/STUDY/(tag+".json")
    prior=read(fixed)
    report_path=folder/VERSION/tag/"report.json"
    d=read(report_path)
    dest=folder/joint.VERSION/tag
    refplan=read(dest/joint.SIDES[0]/"plan.json")
    ensure(refplan["names"]==prior["arms"],"Unexpected methods")
    for lang in ("en","ru"):
        for name in prior["arms"]:
            ensure((dest/"panel"/lang/name/"summary.json").is_file(),"Uncached study")
    roster,panels=joint.panel(root,dest,prior["arms"])
    ensure(roster==refplan["roster"],"Panel identities changed")
    for lang in ("en","ru"):
        inputs=panels[lang]
        name=prior["arms"][0]
        rows,w,point,old,receipt=inputs[name]
        ctl=d["science"][lang]["subset"]
        ensure(ctl["methods"][name]["panel_sha256"]==receipt and len(w)==5000,"Missing resamples")
        cache=folder/VERSION/"cache"/str(prior["n"])/lang/"subset"
        ensure(ctl["draws"]==filehash(cache/"summary.json") and
               read(cache/"summary.json")["draws_sha256"]==filehash(cache/"draws.npz"),"Control changed")
        with np.load(cache/"draws.npz",allow_pickle=False) as data:
            ref=data["kl_shuffle"]
        state=prepare(rows,w)
        rows_out=[]
        for i in range(len(w)):
            p,q,metric=arrays(state,i,i in (0,1,2499,4999))
            limits=bound(p)
            floor=limits["floor"]
            ensure(abs(old["kl_shuffle"][i]-metric)<2e-12 and floor<=metric+1e-12,
                   "Different empirical median or invalid relaxation")
            rows_out.append([floor,limits["uniform"],limits["jensen"],metric,float(ref[i])])
            if (i+1)%1000==0:
                print(tag,lang,i+1,"verified",flush=True)
        a=np.array(rows_out)
        ensure(np.isfinite(a).all() and (a[:,0]<=a[:,1]+1e-12).all(),"Non-finite or inconsistent bound")
        b=a[:,0]<ref
        actual={}
        for arm,(_,_,_,stored,key) in inputs.items():
            ensure((stored["kl_shuffle"]>=a[:,0]-1e-12).all() and
                   key==ctl["methods"][arm]["panel_sha256"],"Other arm below lower bound")
            n=int((stored["kl_shuffle"]<ref).sum())
            ensure(n==ctl["methods"][arm]["estimates"]["native_vary_both"]["improves"][2],"Different comparison")
            actual[arm]=n
        record=dict(study=tag,lang=lang,draws=5000,panels=prior["arms"],fixed=filehash(fixed),
                    ref=ctl["draws"],own=receipt,code=filehash(Path(__file__)),
                    simple_possible=int((a[:,2]<ref).sum()),possible=int(b.sum()),
                    flat_wins=int((a[:,1]<ref).sum()),actual=actual,
                    quantiles=np.quantile(a,[0,.025,.5,.975,1],axis=0).tolist(),
                    margin=np.quantile(a[:,0]-ref,[0,.025,.5,.975,1]).tolist(),
                    keys=["floor","uniform","jensen","observed_first_arm","control"],
                    paired_draws=rows_out,values_sha256=digest(a))
        seal(folder/HERE/tag/(lang+".json"),record)
        print("BOUND",tag,lang,prior["n"],record["possible"],record["simple_possible"],record["flat_wins"],
              *np.round(record["margin"],7).tolist(),actual,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("studies",choices=SCOPES,nargs="+")
    args=cli.parse_args()
    base=args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(base/"checks/median-floor-58.lock"):
        for name in args.studies:
            study(base,name)
