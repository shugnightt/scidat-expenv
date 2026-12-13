"""Nested random balanced panels, without replacement, from the frozen common sources."""
import os
from pathlib import Path
import sys
import numpy as np
from pipeline.io import filehash, lock, read, save
from .uncertainty import load, compute, bands, persist
from .replication import FRESH, CONTROL
from .panel import ensure

STUDY = 'panel-size-night14-v1'
KEYS = ['adaptive_tts','abs_delta','kl_shuffle']
DRAWS = 1000
SEED = 20261214


def analyze(root):
    path = root/'primary-whole-260-v1'/'assessment'
    dest = root/'assessment'/STUDY
    records, hashes, human = {}, {}, {}
    for run in (CONTROL,FRESH):
        r, stats = load(path/run/'whole')
        hashes[run] = stats['observations_sha256']
        records[run]=r
        human[run]={x['pair_id']:(x['lang'],x['text_sha256'],x['tts'],x['perturbation'],x['shuffle'])
                    for x in r if x['origin']=='human'}
    ids=sorted(human[CONTROL].keys() & human[FRESH].keys())
    ensure(len(ids)==256 and all(human[CONTROL][k]==human[FRESH][k] for k in ids), 'Cohort mismatch')
    pos = {k:i for i,k in enumerate(ids)}
    for run in records:
        records[run]=[x for x in records[run] if x['pair_id'] in pos]
        ensure(len(records[run])==512 and all(x['tts'] is not None and x['shuffle'] is not None
               and x['perturbation'] is not None for x in records[run]), 'Missing metric')
    rng=np.random.default_rng(SEED)
    by_lang=[[pos[k] for k in ids if human[CONTROL][k][0].lower()==lang] for lang in ('ru','en')]
    ensure([len(m) for m in by_lang]==[128,128],'Language balance')
    perm=np.array([[rng.permutation(m) for m in by_lang] for _ in range(DRAWS)])
    plan = dict(run=STUDY,seed=SEED,inputs=hashes,ids=ids,code=filehash(Path(__file__)),
                sizes=[20,40,60,120,180,240,256],draws=DRAWS)
    if (dest/'plan.json').exists():
        ensure(plan==read(dest/'plan.json'),'Different plan')
    else:
        save(dest/'plan.json',plan)
    for n in plan['sizes']:
        b = DRAWS if n!=256 else 1
        counts = np.zeros((b,len(ids)),dtype=np.int32)
        counts[np.arange(b)[:,None],perm[:b,:,:n//2].reshape(b,n)] = 1
        ensure(np.all(counts.sum(1)==n),'Nonunique observations')
        archive = dict(counts=counts)
        scores = {}
        desc = {}
        for run, rows in records.items():
            w = counts[:,[pos[r['pair_id']] for r in rows]]
            ref, s = compute(rows,w)
            scores[run]=s
            desc[run]={k:bands(v) for k,v in s.items()}
            archive.update({run+'_'+k:v for k,v in s.items()})
        diff = {k: scores[CONTROL][k] - scores[FRESH][k] for k in scores[CONTROL]}
        better = np.column_stack([diff[k] for k in KEYS])
        ensure(np.isfinite(better).all(),'Undefined outcomes')
        summary=dict(size=n, draws=b, estimates=desc, differences={k:bands(v) for k,v in diff.items()},
                     improves=[int(i) for i in (better>0).sum(axis=0)],
                     joint=int(np.all(better>0,axis=1).sum()),
                     fixed_joint=int(((diff['kl_tts']>0)&(diff['abs_delta']>0)&(diff['kl_shuffle']>0)).sum()))
        persist(dest/str(n),summary,archive)
        print(n,b,summary['improves'],summary['joint'],summary['fixed_joint'],
              [[round(v,5) for v in desc[FRESH][k]['q']] for k in KEYS],flush=True)


if __name__=='__main__':
    os.umask(0o077)
    root = Path(sys.argv[1]).resolve(strict=True)
    with lock(root/'checks'/(STUDY+'.lock')):
        analyze(root)
