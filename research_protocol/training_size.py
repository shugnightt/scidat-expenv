"""Nested 50 -> 300 training pairs. Freeze the original validation parents and exclude is_test."""
import csv
from collections import Counter
from pathlib import Path

from generation.verify_v2 import verify
from pipeline.io import filehash, hexdigest, read, safe_parts
from pipeline.iteration import sources_from
from .assessment import ensure
from .panel import PARENT, normalized

LARGE = 'v2-300-scale-v1'
SMALL = 'iter002-continuation60-v1'


def growth(root, read_panel, groups):
    first, lineage = read_panel(root, SMALL)
    subset, val = groups(first)
    training = {row["source_id"] for row in subset}
    validation = {row["source_id"] for row in val}
    vault = root/'vault'/PARENT
    result = vault/'result'
    verification = verify(result)
    receipt = read(vault/'receipt.json')
    ensure(receipt["run_id"] == PARENT and receipt["boundary"] == 'verified_archive_ready', "Parent identity")
    inventory = {r["path"]:r["sha256"] for r in read(vault/'archive-manifest.json')["files"]}
    for key in ('cohort.json','tables/memberships.csv','input/manifest.json'):
        ensure(filehash(result/key)==inventory[key], "Parent artifact changed: "+key)
    manifest, docs = sources_from(result/'input')
    with (result/'tables/memberships.csv').open(encoding='utf-8-sig') as file:
        members = {d["source_id"]:d for d in csv.DictReader(file)}
    cohort = {d["source_id"]:d for d in read(result/'cohort.json')}
    held = [d for d in docs if d['is_test'] is not False]
    blocked = {d["duplicate_group"] for d in held}
    reserved_text = {normalized(d["text"]) for d in held}
    ensure(len(docs) == len(cohort) == len(members) == 400, "Not the full parent")
    candidates = {}
    for d in docs:
        sid = d['source_id']
        record = cohort[sid]
        if (d['is_test'] is not False or d['duplicate_group'] in blocked or
                normalized(d['text']) in reserved_text or members[sid]["status"] != "ok"):
            continue
        ensure(record['status']=='ok' and record['lang']==members[sid]['lang']==d['lang'] and
               d['sha256']==record['source_sha256']==members[sid]['source_sha256'] and
               d['quintile']==int(members[sid]['quintile']) and record['article_meta']['finish_reason']=='stop',
               "Ineligible V2 pair")
        candidates[sid] = d
    ensure(len(candidates)==len({d["duplicate_group"] for d in candidates.values()})==345 and
           (training|validation)<=set(candidates), "Eligible development inventory")
    records = {r["source_id"]:r for r in first if r["label"]==1}
    for sid, row in records.items():
        ensure(row["sha"] == cohort[sid]["article_sha256"] and row["group"]==candidates[sid]['duplicate_group'],
               "Old pair identity")
    def key(sid):
        d = candidates[sid]
        return d['lang'],d['quintile']
    def rank(sid):
        return hexdigest((LARGE+'/'+sid).encode())
    chosen = set(training)
    for lang in ('ru','en'):
        for quintile in range(1,6):
            pool = [s for s in candidates if s not in validation|chosen and key(s)==(lang,quintile)]
            need = 30-sum(key(s)==(lang,quintile) for s in chosen)
            chosen.update(sorted(pool,key=rank)[:need])
        while sum(key(s)[0]==lang for s in chosen)<150:
            pool = [s for s in candidates if s not in validation|chosen and key(s)[0]==lang]
            cells = Counter(key(s) for s in pool)
            winner = min(cells, key=lambda cell:(-cells[cell],cell))
            chosen.add(min((s for s in pool if key(s)==winner),key=rank))
    ensure(len(chosen)==300 and training<chosen and not chosen & validation, "Not nested")
    rows = []
    for sid in sorted(chosen):
        d, record = candidates[sid],cohort[sid]
        path = record["article_path"]
        data = result.joinpath(*safe_parts(path)).read_bytes()
        ensure(hexdigest(data)==inventory[path]==record["article_sha256"], "Changed G")
        for label,text in enumerate((d['text'],data.decode())):
            rows.append(dict(source_id=sid,lang=d["lang"],label=label,group=d['duplicate_group'],
                             text=text,sha=hexdigest(text.encode()),quintile=d["quintile"]))
    ensure(len({normalized(r['text']) for r in rows+val})==620 and
           not reserved_text.intersection(normalized(r['text']) for r in rows+val), "Text overlap")
    ensure(all(r in rows for r in subset), "Previous training changed")
    strata = Counter(f'{key(sid)[0]}-{key(sid)[1]}' for sid in chosen)
    info = dict(parent=PARENT,parent_archive_sha256=receipt['sha256'],small=lineage,
                inventory=filehash(vault/'archive-manifest.json'),check=verification,cell_counts=dict(strata),
                eligible=len(candidates),held=len(held),selection_sha256=filehash(Path(__file__)))
    print('training parents',len(chosen),'strata',dict(sorted(strata.items())),
          'validation',len(validation),'contains first',len(training),flush=True)
    return rows,val,info
