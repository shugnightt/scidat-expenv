"""Does a sampling field have a visible linguistic correlate at fixed actual author prompts?

Exploratory paired diagnostics only. This never changes the three primary measures,
the released population or an inference-time classifier threshold.
"""
from collections import Counter
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, lock, read, save
from .materialize import ARMS, NIGHT
from .panel import ensure
from .replication import FRESH, PILOT
from .writing import words, grams

ID = 'night14-request-effect-v1'
METRICS = ['mattr100', 'repeated4_fraction', 'log_word_ratio']
SMALL = ['night-a','night-t70','night-p85','night-t115','night-b']
LARGE = ['night-p85-large','night-repeat-large']
SEED = 2026121402


def mattr(tokens, n=100):
    if len(tokens)<n:
        return None
    cnt = Counter(tokens[:n])
    total = len(cnt)
    for i in range(n,len(tokens)):
        x = tokens[i-n]
        cnt[x]-=1
        if not cnt[x]:
            del cnt[x]
        cnt[tokens[i]]+=1
        total += len(cnt)
    # Check every document on a manually counted set of windows.
    if len(tokens) <= 500:
        ensure(total == sum(len(set(z)) for z in grams(tokens,n)), 'MATTR mismatch')
    return total / (n*(len(tokens)-n+1))


def attributes(text, source):
    g,h = words(text),words(source)
    return [mattr(g),1-len(set(grams(g,4)))/(len(g)-3) if len(g)>=4 else None,
            math.log(len(g)/len(h)) if g and h else None]


def inventory(root,name):
    base=root/'lab/runs'/name/'result'
    result={}
    for row in read(base/'cohort.json'):
        if row['status']!='ok':
            continue
        sid=row['source_id']
        h=base/row['source_path']
        g=base/row['article_path']
        ensure(filehash(h)==row['source_sha256'] and filehash(g)==row['article_sha256'],'Text drift')
        req=base/'generation/documents'/hexdigest(sid.encode())/'article/request.json'
        wire=read_record(req)
        ensure(wire['source_id']==sid and wire['stage']=='article','Wire identity')
        raw=dict(wire['payload'])
        fields={k:raw.pop(k) for k in ('temperature','top_p') if k in raw}
        expected=next((NIGHT[k] for k,n in ARMS.items() if n==name and k in NIGHT),{})
        ensure(expected==fields,'Unexpected parameter')
        result[sid]=dict(lang=row['lang'], source=row['source_sha256'], request=digest(raw),
                         text=row['article_sha256'], values=attributes(g.read_text(),h.read_text()))
    return result


def summarize(x,langs,seed):
    ind=np.where(np.isfinite(x))[0]
    v=x[ind]
    if not len(v):
        return {'n':0}
    positives=int((v>0).sum())
    n=int((v!=0).sum())
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(positives,n-positives)+1))/(2**n))
    rng=np.random.default_rng(seed)
    sums=np.zeros(5000)
    for lang in ('ru','en'):
        ii=ind[langs[ind]==lang]
        if len(ii):
            sums+=x[rng.choice(ii,size=(5000,len(ii)),replace=True)].sum(axis=1)
    return dict(n=len(v),omitted=len(x)-len(v),positive=positives,ties=len(v)-n,sign_p=p,
                mean=float(v.mean()),median=float(np.median(v)),
                central95=np.quantile(sums/len(v),[.025,.975]).tolist())


def compute(dest, records, name, contrasts):
    first=next(iter(records.values()))
    ids=sorted(first)
    for side in records.values():
        ensure(set(ids)==set(side) and all(first[i][k]==side[i][k] for i in ids
               for k in ('lang','source','request')),'Unmatched prompts')
    langs=np.array([first[i]['lang'] for i in ids])
    arrays={k:np.asarray([data[i]['values'] for i in ids],float) for k,data in records.items()}
    desc={}
    for label,coeff in contrasts.items():
        diff=sum(v*arrays[k] for k,v in coeff.items())
        desc[label]={}
        for lang in ('all','ru','en'):
            use=np.ones(len(langs),bool) if lang=='all' else langs==lang
            desc[label][lang]={k:summarize(diff[use,j],langs[use],SEED+j) for j,k in enumerate(METRICS)}
        print(name,label,'mattr100',desc[label]['all']['mattr100'],flush=True)
    save(dest/(name+'.json'),dict(ids=ids,seed=SEED,inputs={k:digest(x) for k,x in records.items()},
         code=filehash(Path(__file__)),contrasts=contrasts,metrics=METRICS,descriptive=desc))


def main(root):
    dest=root/'assessment'/ID
    for parent,modes in ((PILOT,SMALL),(FRESH,LARGE)):
        data={}
        for m in ['original']+modes:
            if m!='original':
                while not (root/'checks'/(ARMS[m]+'-payloads.json')).is_file():
                    time.sleep(20)
            data[m]=inventory(root,parent if m=='original' else ARMS[m])
            save(dest/(parent+'-'+m+'.json'),data[m])
            if m=='night-a':
                compute(dest,data,'pilot-first-control',{'A-original':{'night-a':1,'original':-1}})
        if parent==PILOT:
            compute(dest,data,'pilot-all',{'high-low':{'night-t115':1,'night-t70':-1},
                    'controls-p85':{'night-a':.5,'night-b':.5,'night-p85':-1},
                    'B-A':{'night-b':1,'night-a':-1}})
        else:
            compute(dest,data,'large-all',{'controls-p85':{'original':.5,'night-repeat-large':.5,
                    'night-p85-large':-1},'repeat-original':{'night-repeat-large':1,'original':-1}})


if __name__=='__main__':
    os.umask(0o077)
    root=Path(sys.argv[1]).resolve(strict=True)
    with lock(root/'checks'/(ID+'.lock')):
        main(root)
