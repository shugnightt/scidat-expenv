"""Eight independent operator repeats at full coverage. Never replaces the main estimates."""
import argparse
from contextlib import ExitStack
import csv
from io import StringIO
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from .assessment import ensure

ROUNDS = 8
ORIGINAL = 'iter034-commission60-v1'
KEY = 'whole-operators-eight-v1'
# Original eight-round cache, git d4154ed. Only panel membership handling changes.
LEGACY = 'b46e6f4d0e6452c18298beea7c830ec41d62f1850629d19810cb53fe5eff50da'


def operation(turn, sid, side, language, name):
    return int(hexdigest(canonical([KEY,turn,sid,side,language,name]))[:16],16)


def freeze(path, item):
    if path.exists():
        ensure(read(path)==item, 'Changed repeat inputs or outputs: '+path.name)
    else:
        save(path,item)


def checked_trace(parent, obs, text):
    signature = obs['transformation_signature']
    trace = parent.json('transformations/'+signature+'.json')
    check = trace.pop('payload_sha256')
    ensure(check==hexdigest(canonical(trace)) and trace['signature']==signature and
           all(obs[k]==trace[k] for k in ('source_id','origin','lang','text_sha256')) and
           trace['text_sha256']==hexdigest(text.encode()) and trace['segmenter']=='sat-12l-sm' and
           trace['lexical_profile']=='eligible_words_v1', "Operator trace mismatch")
    return trace


def basis(parent, row, text, trace, readers):
    from transforms import checked, lookup, shuffle
    from transforms.lexical import inventory,substitute_available
    from measurement.engine import digest,component_signatures
    lang = row["lang"]
    if lang not in readers:
        readers[lang] = lookup(lang,checked(lang))
    positions, available = inventory(text,readers[lang])
    changes = trace['operation_seeds']
    first, info = substitute_available(text,positions,available,.7,random.Random(changes['eligible_words']))
    second, slots, order = shuffle(text,trace['spans'],.7,random.Random(changes['reverse']))
    ensure(first==trace['perturbed'] and info==trace['perturbation_trace'] and second==trace['shuffled'] and
           slots==trace["selected_slots"] and order==trace["sentence_order"], "Could not reproduce official operators")
    method = parent.json("measurement-checkpoints/method.json")
    ensure(digest(method)==row["measurement_signature"], "Method digest")
    key = [row['source_id'],row['origin']]
    emb = digest([component_signatures(method)['shifts'],key,lang,row["text_sha256"]])
    original_path = "measurement-checkpoints/"+digest(key)+"/e5-full-"+row['text_sha256']+".json"
    prior = None
    if original_path in parent.files:
        item = parent.json(original_path)
        ensure(item['payload_sha256']==digest(item['value']) and
               item['dependency_hash']==digest([emb,'full',row['text_sha256']]), "Original embedding")
        prior = item["value"]
        cov = prior["coverage"]
        ensure(cov['tokens_covered']==cov['n_tokens'] and cov['input_sha256']==row['text_sha256'],
               "Partial original vector")
    return positions,available,prior


def prepare(root,area,run):
    from .uncertainty import load
    from pipeline.segment_source import open_parent
    from transforms import shuffle
    from transforms.lexical import substitute_available
    from measurement.engine import configuration
    readers, indexed = {},{}
    stats,ref = load(root/'assessment'/run/'whole')
    obs = {(r['source_id'],r['origin']):r for r in stats}
    ensure(stats and len(stats)==len(obs),"Duplicate or empty official roster")
    with open_parent(root/'lab/exports'/(run+'.zip')) as archive:
        ensure(not archive.conditions['synthetic'] and run==archive.run_id, "Expected real archive")
        supplied = archive.conditions['settings']
        expected = dict(sat_model='sat-12l-sm',lexical_profile='eligible_words_v1',seed=42,shuffle_fraction=.7,
                        synonym_fraction=.7,dose_calibration=None)
        ensure(supplied["transforms"]==expected, "Different official operators")
        cohort = {d["source_id"]:d for d in archive.json("cohort.json")}
        members = list(csv.DictReader(StringIO(archive.bytes("tables/memberships.csv").decode("utf-8-sig"))))
        keep = {m["source_id"] for m in members if m["status"]=="ok"}
        ensure(len(members)==len(cohort)==60 and {m["source_id"] for m in members}==set(cohort)
               and set(obs)=={(i,s) for i in keep for s in ("human","generated")},
               "Use exactly the official eligible pairs from the registered panel")
        cfg = configuration(supplied)
        for i,row in enumerate(archive.json('measurements.json'),1):
            sid,side,lang = row['source_id'],row['origin'],row['lang']
            if sid not in keep:
                continue
            original = obs[sid,side]
            ensure(all(original[k]==row[k] for k in ('text_sha256','measurement_signature','perturbation','shuffle')),
                   "Official observation mismatch")
            sha = row['text_sha256']
            ident = hexdigest(canonical([KEY,sid,side,lang,sha,row["measurement_signature"]]))
            manifest = area/'operators'/(ident+'.json')
            path = cohort[sid]['source_path' if side=='human' else 'article_path']
            text = archive.bytes(path).decode()
            trace = checked_trace(archive,row,text)
            record = dict(source_id=sid,origin=side,lang=lang,sha=sha,quintile=original['quintile'],
                          signature=row["measurement_signature"],official=trace['signature'])
            if not manifest.exists():
                positions, available,prior = basis(archive,row,text,trace,readers)
                rounds = []
                for number in range(ROUNDS):
                    words = operation(number,sid,side,lang,'eligible_words')
                    order = operation(number,sid,side,lang,'reverse')
                    changed, log = substitute_available(text,positions,available,.7,random.Random(words))
                    permuted,_,_ = shuffle(text,trace['spans'],.7,random.Random(order))
                    ensure(changed and permuted and log["k"]==trace["perturbation_trace"]["k"],"Unequal dose")
                    rounds.append(dict(perturbed=changed,shuffled=permuted,words=words,reverse=order))
                save(manifest,dict(metadata=record,text=text,cache=prior,rounds=rounds))
            else:
                ensure(read(manifest)["metadata"]==record,"Unexpected duplicate")
            indexed[ident] = dict(record,manifest_sha256=filehash(manifest))
            if i%20==0:
                print('prepared',run,i,flush=True)
        ensure(len(indexed)==len(obs), "Missing preparation")
        info = dict(key=KEY,archive=archive.lineage,observations=ref['observations_sha256'],cfg=cfg,
                    rounds=ROUNDS,records=indexed,code=filehash(Path(__file__)))
        freeze(area/'plans'/(run+'.json'),info)
        print('plan',run,len(indexed),flush=True)


def plans(area,runs):
    all_docs,config = {},None
    reference, parent_ids = None, None
    for run in runs:
        plan = read(area/'plans'/(run+'.json'))
        ensure(plan['key']==KEY and plan['code'] in (LEGACY,filehash(Path(__file__))) and plan["rounds"]==ROUNDS,
               "Changed repetition plan")
        cfg = plan['cfg']
        if config is None:
            config = cfg
        ensure(config==cfg, "Different E5 settings")
        humans = set()
        for key,meta in plan['records'].items():
            info = dict(meta, cache_code=plan["code"])
            other = all_docs.setdefault(key,info)
            ensure(other==dict(meta,cache_code=other["cache_code"]), "Changed shared record")
            if plan["code"]==LEGACY:
                other["cache_code"]=LEGACY
            if meta['origin']=='human':
                humans.add(key)
        reference = humans if reference is None else reference & humans
        official = {all_docs[k]["source_id"] for k in humans}
        parent_ids = official if parent_ids is None else parent_ids & official
    ids = {all_docs[key]["source_id"] for key in reference}
    ensure(ids==parent_ids and len(ids)==len(reference)>=2, "No common unaltered H panel")
    all_docs = {key:m for key,m in all_docs.items() if m["source_id"] in ids}
    ensure({k for k,m in all_docs.items() if m["origin"]=="human"}==reference, "Human identities do not match")
    ensure(len({v['signature'] for v in all_docs.values()})==1, "Different method signatures")
    return all_docs,config


def execute(area,runs):
    from measurement.encoders import encoder,document_embedding
    from measurement.engine import digest,checkpoint
    from measurement.geometry import cosine_shift
    records,cfg = plans(area,runs)
    total = len(records)
    t0 = time.monotonic()
    with ExitStack() as stack:
        instance = None
        def encode(t):
            nonlocal instance
            if instance is None:
                instance = stack.enter_context(encoder('text',cfg,False))
            vector,cov = document_embedding(instance,t,'full')
            return dict(vector=vector.tolist(),coverage=cov)
        for turn in range(ROUNDS):
            values = {}
            for i,(ident,meta) in enumerate(sorted(records.items()),1):
                source = area/'operators'/(ident+'.json')
                dep = digest([meta["manifest_sha256"],turn,KEY,meta["cache_code"]])
                def evaluate():
                    ensure(not (area/'values'/str(turn)/(ident+'.json')).exists(),
                           "Incompatible cache. Supply all corresponding original plans")
                    ensure(meta["manifest_sha256"]==filehash(source),"Different frozen transformation set")
                    obj = read(source)
                    record = obj['rounds'][turn]
                    base = obj['cache'] or checkpoint(area/'originals',ident,digest([ident,meta["signature"]]),
                                                       lambda:encode(obj["text"]))
                    def check(entry,text):
                        cov = entry['coverage']
                        ensure(cov['input_sha256']==hexdigest(text.encode()) and
                               cov['tokens_covered']==cov['n_tokens']>0, "Incomplete E5")
                        return np.asarray(entry['vector'],dtype=float)
                    v = check(base,obj["text"])
                    obs = {}
                    for a,b in (('perturbed','perturbation'),('shuffled','shuffle')):
                        t = record[a]
                        item = encode(t) if t!=obj['text'] else base
                        x = check(item,t)
                        shift = cosine_shift(v,x)
                        ensure(shift is not None and 0<=shift<=2, "Invalid cosine distance")
                        obs[b] = shift
                        obs[b+'_coverage'] = item['coverage']
                    return obs
                values[ident] = checkpoint(area/'values'/str(turn),ident,dep,evaluate)
                if i%30==0 or i==total:
                    print('full',turn+1,i,total,'elapsed',round(time.monotonic()-t0),flush=True)


def summarize(area,runs,study):
    from .uncertainty import bands
    from measurement.bootstrap import draws_for,BOOTSTRAP_SEED,REPEATS
    from measurement.statistics import index_shuffle
    from measurement.engine import checkpoint,digest
    def missing():
        raise ValueError("Missing or incompatible round")
    docs,_ = plans(area,runs)
    values = {}
    code = filehash(Path(__file__))
    for ident,meta in docs.items():
        values[ident] = []
        for turn in range(ROUNDS):
            dep = digest([meta["manifest_sha256"],turn,KEY,meta["cache_code"]])
            values[ident].append(checkpoint(area/'values'/str(turn),ident,dep,missing))
    result = dict(runs=runs, code=code, inputs={k:filehash(area/'plans'/(k+'.json')) for k in runs},
                  rounds=ROUNDS,scopes={})
    for lang in ('ALL','ru','en'):
        panel = dict(measures={},effects={})
        effects = {}
        for pos,run in enumerate(runs):
            obs = read(area/'plans'/(run+'.json'))['records']
            ids = sorted({meta['source_id'] for meta in docs.values() if lang in ('ALL',meta['lang'])})
            ensure(len(ids)>=2, "Common language panel too small")
            by_key = {(meta['source_id'],meta['origin']):ident for ident,meta in obs.items()}
            a = [by_key[sid,'human'] for sid in ids]
            b = [by_key[sid,'generated'] for sid in ids]
            if not pos:
                common = a
                counts = draws_for([docs[x] for x in a],REPEATS,BOOTSTRAP_SEED)
            ensure(common==a,"Changed parent panel")
            distances = [np.array([[v['perturbation'] for v in values[x]] for x in group]) for group in (a,b)]
            h,g = [d.mean(axis=1) for d in distances]
            ensure(np.all(h>0) and np.all(g>0),"Missing lexical contrast")
            delta = math.log(h.mean()/g.mean())
            rounds = np.log(distances[0].mean(axis=0)/distances[1].mean(axis=0))
            samples = np.log((counts@h)/(counts@g))
            order = []
            for t in range(ROUNDS+1):
                records = []
                for key in a+b:
                    v = [r['shuffle'] for r in values[key]]
                    shift = v[t] if t<ROUNDS else float(np.mean(v))
                    records.append(dict(docs[key],shuffle=shift))
                order.append(index_shuffle(records)['value'])
            panel["measures"][run] = dict(n=len(a),delta=delta,by_round=rounds.tolist(),
                    abs_delta=bands(abs(samples)),permutation_by_round=order[:-1],permutation_of_average=order[-1])
            print(lang,run,len(a),'mean shifts',round(delta,5),round(order[-1],5),
                  'delta range',min(rounds).round(5),max(rounds).round(5),flush=True)
            for other,(d,r,s) in effects.items():
                gain = abs(d)-abs(delta)
                diff = abs(s)-abs(samples)
                wins = int((abs(r)>abs(rounds)).sum())
                panel["effects"][other+' -> '+run] = dict(gain=gain,interval=bands(diff),favorable=wins)
                print('gain',other,run,round(gain,6),wins,np.quantile(diff,[.025,.975]).round(6),flush=True)
            effects[run] = delta,rounds,samples
        result['scopes'][lang] = panel
    freeze(area/'contrasts'/(identifier(study)+'.json'),result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('mode',choices=('prepare','measure','compare'))
    parser.add_argument('runs',nargs='+')
    parser.add_argument('--study')
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    checkout = (root/'code'/ORIGINAL).resolve(strict=True)
    ensure(checkout.parent==(root/'code').resolve(), "Invalid checkout")
    sys.path.insert(0,str(checkout))
    os.chdir(checkout)
    import run
    run.runtime_environment(False)
    os.umask(0o077)
    area = root/'assessment'/KEY
    names = [identifier(t) for t in opt.runs]
    ensure(len(set(names))==len(names),"Duplicate arm")
    if opt.mode=='prepare':
        for name in names:
            with lock(area/'prepare.lock'):
                prepare(root,area,name)
    else:
        with lock(area/'measure.lock'):
            if opt.mode=='measure':
                execute(area,names)
            else:
                ensure(opt.study,"Supply a new comparison ID")
                summarize(area,names,opt.study)


if __name__ == '__main__':
    main()
