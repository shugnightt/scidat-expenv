"""Control on the larger panel and a separate census of every completed arm."""
import os
from pathlib import Path
import subprocess
import sys
import time

from pipeline.io import filehash, lock, read, save
from .materialize import ARMS, NIGHT
from .night_gate import slot
from .night_queue import generate, wait
from .replication import FRESH, PILOT
from .panel import ensure
from .writing import inspect

CONTROL = 'night-repeat-large'
TREATMENT = 'night-p85-large'


def verified(root, mode):
    path = root/'checks'/(ARMS[mode]+'-payloads.json')
    while not path.is_file():
        time.sleep(20)
    r = read(path)
    ensure(r['cohort']==filehash(root/'lab/runs'/ARMS[mode]/'result/cohort.json') and
           r['requested']==NIGHT[mode], 'Different cohort or payload')
    return r


def replicate(root):
    # The first queue finishes the treatment. Re-enter only after actual wire identity is confirmed.
    treated = verified(root,TREATMENT)
    generate(root,[CONTROL])
    repeated = verified(root,CONTROL)
    ensure(repeated['parent']==treated['parent']==FRESH and
           len(repeated['hashes'])==259 and
           {k:v[0] for k,v in treated['hashes'].items()} ==
           {k:v[0] for k,v in repeated['hashes'].items()} and
           all(a==b for a,b in repeated['hashes'].values()),'Different panel or briefs')
    lab = root/'lab'
    name = ARMS[CONTROL]
    wait(lab,name,'receipt.json')
    def call(module,*args):
        subprocess.run([sys.executable,'-B','-u','-m','research_protocol.'+module,str(root),*args],check=True)
    for fmt in ('whole','segments'):
        if fmt == 'whole':
            call('assessment',name,'--whole-only')
        else:
            with slot(lab):
                call('assessment',name)
        for ref in (FRESH, ARMS[TREATMENT]):
            while not (root/'assessment'/ref/fmt/'summary.json').is_file():
                time.sleep(40)
        call('uncertainty','night14-common260-'+fmt+'-v1',FRESH,name,ARMS[TREATMENT],'--formats',fmt)


def census(root):
    target = root/'assessment/night14-census-v1'
    target.mkdir(exist_ok=True, parents=True)
    for mode in NIGHT:
        wire = verified(root,mode)
        name = ARMS[mode]
        run = root/'lab/runs'/name/'result'
        parent = root/'lab/runs'/wire['parent']/'result'
        inspect(run,target/(name+'.json'))
        rows = [r for r in read(run/'cohort.json') if r['status']=='ok']
        old = {r['source_id']:r for r in read(parent/'cohort.json') if r['status']=='ok'}
        ensure(len(rows)==len(old)==len(wire['hashes']) and
               all(old[r['source_id']]['source_sha256']==r['source_sha256'] for r in rows),
               'Response inventory or human mismatch')
        identical = [r['source_id'] for r in rows
                     if r['article_sha256']==old[r['source_id']]['article_sha256']]
        save(target/(name+'-comparison.json'),dict(wire_parent=wire['parent'],n=len(rows),
             identical=identical, audit=filehash(target/(name+'.json')), source=wire['cohort']))
        print(name, 'reproduced normalized text',len(identical),'of',len(rows),flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    root = Path(sys.argv[1]).resolve(strict=True)
    action=sys.argv[2]
    with lock(root/'checks'/('night14-'+action+'.lock')):
        {'replicate':replicate,'census':census}[action](root)
