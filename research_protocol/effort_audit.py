"""Verify the writer intervention on every assigned document, including unfinished responses."""
from collections import Counter
import os
from pathlib import Path
import statistics
import sys

from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, read, save, lock
from .assessment import ensure
from .delivery_audit import flags
from .writing import stage_info

ARMS = {"low":"iter037b-plain-low60-v1","max":"iter037a-plain-max60-v1"}


def one(root, effort):
    name = ARMS[effort]
    result = root/'lab/runs'/name/'result'
    cond = read(result/'conditions.json')
    snap = read_record(result/'generation/snapshot.json')
    ensure(cond['run_id']==name and not cond['synthetic'] and snap['config']==cond['settings']['generation']
           and snap['config']['article_reasoning_effort']==effort and
           snap['config']['stream_deadline_seconds']==7200 and
           snap['config']['article_max_completion_tokens']==65536, "Unexpected study conditions")
    index = {x["source_id"]:x for x in snap["sources"]}
    data = {}
    for entry in read(result/'cohort.json'):
        sid = entry['source_id']
        h = result/entry['source_path']
        ensure(sid not in data and index[sid]['lang']==entry['lang'] and
               index[sid]["source_sha256"]==filehash(h)==entry['source_sha256'], "Changed H")
        sreq, sresp = stage_info(result,sid,'summary')
        ensure(sresp['meta']==entry['summary_meta'] and sresp['meta']['finish_reason']=='stop', "S")
        folder = result/'generation/documents'/hexdigest(sid.encode())/'article'
        req = read_record(folder/'request.json')
        payload = req['payload']
        control = {k:v for k,v in payload.items() if k != 'reasoning_effort'}
        ensure(req['stage']=='article' and req["source_id"]==sid and payload["reasoning_effort"]==effort
               and payload['max_completion_tokens']==65536 and payload['chat_template_kwargs']['thinking'] and
               sresp["normalized"] in payload['messages'][-1]["content"] and
               req['stage_sha256']==digest(dict(snapshot_sha256=digest(snap),source_id=sid,stage='article',
                                                request_sha256=digest(payload))), "Invalid writer request")
        trials = [read_record(p) for p in sorted(folder.glob('attempt-*.json'))]
        ensure(trials and all(a['stage_sha256']==req['stage_sha256'] and a['attempt']==i and
               a['state']!='started' for i,a in enumerate(trials,1)), "Unverified attempt")
        ensure(not any(t['state']=='succeeded' for t in trials[:-1]), "Selection after success")
        x = trials[-1]
        answer = x.get('response') or {}
        meta = answer.get('meta') or {}
        usage = meta.get('usage') or {}
        reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens',
                                                                        usage.get('reasoning_tokens'))
        total = usage.get('completion_tokens')
        record = dict(source_id=sid, lang=entry["lang"], source=entry['source_sha256'],
                      first_query=digest(sreq['payload']), first_answer=digest(sresp),
                      common_query=digest(control), query=digest(payload), attempts=len(trials),
                      elapsed=sum(t['duration_seconds'] for t in trials), states=[t['state'] for t in trials],
                      output=total, reasoning=reasoning, usage_anomaly=meta.get('usage_anomaly'),
                      prompt=usage.get('prompt_tokens'), finish=meta.get('finish_reason'), status=entry['status'],
                      model=meta.get('model'), fingerprint=meta.get('system_fingerprint'))
        if entry['status']=='ok':
            text = answer['normalized']
            ensure(meta==entry['article_meta'] and x['state']=='succeeded' and
                   ' '.join(answer['raw'].split())==text and meta['finish_reason']=='stop' and
                   filehash(result/entry['article_path'])==entry["article_sha256"]==hexdigest(text.encode()),
                   "Final response mismatch")
            record.update(sha=entry['article_sha256'], chars=len(text), source_chars=len(h.read_bytes().decode()),
                          narrow=flags(text)['narrow'], chat=bool(flags(text)['chat']),
                          any_marker=flags(text)['any_flag'])
        data[sid] = record
    ensure(set(data)==set(index) and len(data)==60,"Not all assigned parents are present")
    return dict(name=name, manifest=cond["dataset_manifest_sha256"], snapshot=digest(snap),
                cohort=filehash(result/'cohort.json'), observations=data)


def summarize(rows):
    ok = [r for r in rows if r['status']=='ok']
    agg = dict(n=len(rows), statuses=dict(Counter(r['status'] for r in rows)),
               attempts=sum(r['attempts'] for r in rows), stop=sum(r['finish']=='stop' for r in rows),
               length=sum(r['finish']=='length' for r in rows), anomalies=sum(bool(r['usage_anomaly']) for r in rows),
               over_old_cap=sum((r['output'] or 0)>32768 for r in rows),
               narrow=sum(r['narrow'] for r in ok), chat=sum(r['chat'] for r in ok),
               any_marker=sum(r['any_marker'] for r in ok))
    for k in ('output','reasoning','elapsed','prompt'):
        vals = [r[k] for r in rows if r[k] is not None]
        if vals:
            agg[k] = dict(n=len(vals),median=statistics.median(vals),total=sum(vals),maximum=max(vals))
    if ok:
        agg['median_char_ratio'] = statistics.median(r['chars']/r['source_chars'] for r in ok)
    return agg


def audit(root, both):
    arms = {k:one(root,k) for k in (ARMS if both else ('low',))}
    result = dict(arms=arms,code=filehash(Path(__file__)))
    for name,obj in arms.items():
        rows = list(obj['observations'].values())
        obj['stats'] = {lg:summarize([r for r in rows if lg=='all' or r['lang']==lg])
                        for lg in ('all','ru','en')}
        t = obj['stats']['all']
        print(name,t['statuses'],t['attempts'],t['stop'],t['length'],t['over_old_cap'],
              t['narrow'],t['chat'],t['any_marker'],t.get('median_char_ratio'),flush=True)
        for k in ('output','reasoning','elapsed'):
            print(name,k,t.get(k),flush=True)
    if both:
        a,b = arms['low'],arms['max']
        ensure(a['manifest']==b['manifest'] and set(a['observations'])==set(b['observations']),"Wrong panel")
        pairs = [(r,b['observations'][i]) for i,r in a['observations'].items()]
        must_match = ('source','lang','first_query','first_answer','common_query')
        for k in must_match:
            ensure(all(x[k]==y[k] for x,y in pairs), "Different messages or source: "+k)
        result["matches"] = {k:sum(x.get(k)==y.get(k) for x,y in pairs)
                             for k in (*must_match,'model','fingerprint','prompt')}
        result["common_successes"] = sum(x['status']==y['status']=='ok' for x,y in pairs)
        print('matched',result['matches'],'both complete',result["common_successes"],flush=True)
    dest = root/'assessment/effort-v1'/('matched.json' if both else 'low.json')
    with lock(dest.with_suffix('.lock')):
        if dest.exists():
            ensure(read(dest)==result,"Effort audit changed")
        else:
            save(dest,result)


if __name__ == '__main__':
    os.umask(0o077)
    audit(Path(sys.argv[1]).resolve(strict=True), '--both' in sys.argv[2:])
