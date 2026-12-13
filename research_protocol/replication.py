"""Freeze a disjoint 260-source panel and a separate, paired detector split before generation."""
from collections import Counter
import csv
import os
from pathlib import Path
import sys

from generation.verify_v2 import verify
from pipeline.io import canonical, filehash, hexdigest, lock, read, save
from pipeline.iteration import sources_from
from .panel import PANEL, PARENT, ensure, normalized, put, select

STUDY = 'study260-replication-v1'
FRESH = 'iter038-plain260-v1'
CONTROL = 'iter002-control260-v1'
PILOT = 'iter037b-plain-low60-v1'
REFERENCE = 'iter002-continuation60-v1'


def rank(tag,sid):
    return hexdigest(canonical([STUDY,tag,sid]))


def seal(path,record):
    if path.exists():
        ensure(read(path)==record, 'Frozen plan changed: '+path.name)
    else:
        save(path,record)


def prepare(root):
    base = root/'vault'/PARENT/'result'
    inventory = {x["path"]:x["sha256"] for x in read(base.parent/'archive-manifest.json')['files']}
    for path in ('input/manifest.json','tables/memberships.csv','cohort.json'):
        ensure(filehash(base/path)==inventory[path], 'Parent input changed')
    check = verify(base)
    original, pool = sources_from(base/'input')
    pilot, development = sources_from(root/'datasets'/PANEL)
    ensure(len(pool)==400 and len(development)==60 and select(base)==pilot, "Development membership drift")
    with (base/'tables/memberships.csv').open(encoding='utf-8-sig') as file:
        membership = {d["source_id"]:d["status"] for d in csv.DictReader(file)}
    dev = {d["source_id"] for d in development}
    excluded = [d for d in pool if d['is_test'] is not False or d['source_id'] in dev]
    groups = {d['duplicate_group'] for d in excluded}
    text = {normalized(d['text']) for d in excluded}
    available = {}
    for d in sorted(pool,key=lambda d:rank('sample',d['source_id'])):
        sid = d["source_id"]
        key = normalized(d["text"])
        if (d['is_test'] is not False or sid in dev or d['duplicate_group'] in groups or
                key in text or membership[sid]!='ok'):
            continue
        available[sid] = d
        groups.add(d['duplicate_group'])
        text.add(key)
    counts = Counter(d['lang'] for d in available.values())
    ensure(counts=={'ru':151,'en':134},'Unexpected number of eligible sources: '+str(counts))
    sample = set()
    roles = {sid:'train' for sid in dev}
    by_cell = {}
    for lg in ('ru','en'):
        cells = {q:[sid for sid,d in available.items() if d['lang']==lg and d['quintile']==q]
                 for q in range(1,6)}
        keep = {q:ids[:26] for q,ids in cells.items()}
        while sum(len(ids) for ids in keep.values())<130:
            cell = min(cells,key=lambda k:(len(keep[k])-len(cells[k]),k))
            keep[cell].append(cells[cell][len(keep[cell])])
        for q,ids in keep.items():
            ordered = sorted(ids,key=lambda i:rank('role',i))
            ensure(len(ordered)>=6,'Missing stratum')
            sample.update(ids)
            by_cell[lg+'-'+str(q)] = len(ids)
            for i,sid in enumerate(ordered):
                roles[sid] = 'validation' if i<3 else 'internal_test' if i<6 else 'train'
    ensure(len(sample)==260 and not sample & dev and
           Counter(roles.values())=={'train':260,'validation':30,'internal_test':30},'Role drift')
    all_rows = {d["source_id"]:d for d in pool if d["source_id"] in roles}
    ensure(len({v['duplicate_group'] for v in all_rows.values()})==320 and
           len({normalized(v['text']) for v in all_rows.values()})==320,'Repeated group')
    docs = [{k:v for k,v in available[sid].items() if k!='text'} for sid in
            sorted(sample,key=lambda s:rank('order',s))]
    manifest = dict(original,dataset_id=STUDY,count=260,languages={'ru':130,'en':130},documents=docs,
                    selection=dict(mode='disjoint_v2_success_non_test',parent=PARENT,development=PANEL,
                                   parent_manifest_sha256=inventory["input/manifest.json"],
                                   membership_sha256=inventory["tables/memberships.csv"],
                                   pilot_manifest_sha256=filehash(root/'datasets'/PANEL/'manifest.json'),
                                   cell_counts=by_cell,
                                   strata=[dict(lang=lg,quintile=q,selected=[d["source_id"] for d in docs
                                             if d["lang"]==lg and d["quintile"]==q])
                                           for lg in ("ru","en") for q in range(1,6)],
                                   algorithm='sha256(canonical([dataset_id, purpose, source_id]))'))
    destination = root/'datasets'/STUDY
    for d in docs:
        put(destination/d['path'],available[d['source_id']]['text'].encode())
    seal(destination/'manifest.json',manifest)
    validated, loaded = sources_from(destination)
    ensure(validated==manifest and len(loaded)==260,'Incomplete materialization')
    splits = {sid:dict(role=role,arm='development' if sid in dev else 'replication',
                       **{k:all_rows[sid][k] for k in ('lang','quintile','sha256','duplicate_group')})
              for sid,role in roles.items()}
    plan = dict(panel=STUDY,manifest_sha256=filehash(destination/'manifest.json'),roles=splits,
                pilot_sha256=manifest['selection']['pilot_manifest_sha256'], eligibility=dict(counts),
                input_code=filehash(Path(__file__)),generation=FRESH,control=CONTROL,verified=check,
                model_seeds=[20261212087,20261212088])
    seal(root/'checks'/(STUDY+'.json'),plan)
    print(STUDY,plan['manifest_sha256'],by_cell,dict(Counter(roles.values())),flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    folder = Path(sys.argv[1]).resolve(strict=True)
    with lock(folder/'checks'/(STUDY+'.lock')):
        prepare(folder)
