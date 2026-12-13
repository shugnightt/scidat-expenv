"""Replay the exploratory 58-source check including actual pilot strata."""
from collections import Counter
import os
from pathlib import Path
import sys
import numpy as np
from .uncertainty import load, compute, persist, bands
from .replication import CONTROL, FRESH, REFERENCE, PILOT
from .panel import ensure


def meta(rows):
    return {r['pair_id']:(r['lang'],r['quintile'],r['text_sha256']) for r in rows if r['origin']=='human'}


def main(root):
    out=root/'assessment/panel-size-night14-pilot58-v1'
    ensure(not out.exists(),'Exploratory result already present')
    early=root/'primary-whole-260-v1'/'assessment'
    a,b,c,d=[load(src/m/'whole')[0] for src,m in [(early,CONTROL),(early,FRESH),
                                   (root/'assessment',REFERENCE),(root/'assessment',PILOT)]]
    A,B,C,D=map(meta,[a,b,c,d])
    ids=sorted(A.keys()&B.keys())
    u=sorted(C.keys()&D.keys())
    ensure((len(ids),len(u))==(256,58) and not set(ids)&set(u) and all(A[k]==B[k] for k in ids)
           and all(C[k]==D[k] for k in u),'Different humans or pilot overlap')
    groups=Counter(D[k][:2] for k in u)
    rng=np.random.default_rng(2026121401)
    n=2000
    w=np.zeros((n,256),dtype=np.int32)
    for key,count in sorted(groups.items()):
        options=[i for i,k in enumerate(ids) if B[k][:2]==key]
        for row in w:
            row[rng.choice(options,count,replace=False)]=1
    ensure(np.all(w.sum(1)==58),'Wrong size')
    keys=['adaptive_tts','abs_delta','kl_shuffle']
    arr,pilot,desc,pts,samp={'counts':w},{},{},[],[]
    for name,rows in [(REFERENCE,c),(PILOT,d)]:
        sub=[r for r in rows if r['pair_id'] in u]
        ref,_=compute(sub,np.ones((1,len(sub)),np.int32))
        pts.append(np.array([ref[k] for k in keys]))
        pilot[name]=pts[-1].tolist()
    for name,rows in [(CONTROL,a),(FRESH,b)]:
        sub=[r for r in rows if r['pair_id'] in ids]
        ref,s=compute(sub,w[:,[ids.index(r['pair_id']) for r in sub]])
        samp.append(np.column_stack([s[k] for k in keys]))
        arr[name]=samp[-1]
        desc[name]={k:bands(s[k]) for k in keys}
    change=pts[0]-pts[1]
    delta=samp[0]-samp[1]
    report=dict(ids=ids,pilot_ids=u,seed=2026121401,draws=n,pilot=pilot,estimates=desc,
                better=(delta>0).sum(0).tolist(),joint=int((delta>0).all(1).sum()),
                as_good_as_pilot=(samp[1]<=pts[1]).sum(0).tolist(),
                as_good_difference=(delta>=change).sum(0).tolist(),
                quantiles=np.quantile(delta,[.025,.5,.975],axis=0).tolist())
    persist(out,report,arr)


if __name__=='__main__':
    os.umask(0o077)
    main(Path(sys.argv[1]).resolve(strict=True))
