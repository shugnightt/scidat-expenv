"""Server-only queue. Never replace a failed/omitted output or reselect arms from scores."""
from pathlib import Path
import os
import subprocess
import sys
import time
from pipeline.io import filehash, lock, read, save
from generation.records import read_record, digest
from .materialize import ARMS, NIGHT
from .night_gate import slot
from .panel import PANEL, ensure
from .replication import STUDY, PILOT, FRESH, CONTROL


def wait(lab, name, boundary):
    run = lab/'runs'/name
    while not (run/boundary).is_file():
        state = run/'status.json'
        if state.is_file() and read(state)['status'] in {'failed','interrupted'}:
            raise RuntimeError(name+' failed before '+boundary)
        time.sleep(13)


def audit(root, mode):
    name = ARMS[mode]
    parent = FRESH if mode.endswith('large') else PILOT
    run = root/'lab/runs'/name/'result'
    base = root/'lab/runs'/parent/'result'
    checks = {}
    for path in sorted((run/'generation/documents').glob('*/article/request.json')):
        r = read_record(path)
        original = read_record(base/path.relative_to(run))
        ensure(original['source_id']==r['source_id'] and
               r['payload']==dict(original['payload'], **NIGHT[mode]), 'Different material or writer')
        checks[r['source_id']] = [digest(original['payload']),digest(r['payload'])]
    cohort = read(run/'cohort.json')
    ensure(len(cohort) == (260 if mode.endswith('large') else 60) and
           {d['source_id'] for d in cohort if d['status']=='ok'} == set(checks),
           'Missing author request')
    save(root/'checks'/(name+'-payloads.json'),dict(parent=parent, requested=NIGHT[mode], hashes=checks,
         cohort=filehash(run/'cohort.json')))
    print('IDENTICAL EXCEPT DECLARED FIELDS',name,len(checks),flush=True)


def generate(root, modes=None):
    lab = root/'lab'
    env = dict(os.environ, SCIDAT_PARENT_WORKSPACE=str(lab))
    for mode in (modes if modes is not None else [k for k in NIGHT if k != 'night-repeat-large']):
        name = ARMS[mode]
        large = mode.endswith('large')
        if large:
            print('waiting for parent receipts',FRESH,CONTROL,flush=True)
            for previous in (FRESH,CONTROL):
                wait(lab,previous,'receipt.json')
        info = read(root/'checks'/(name+'-preflight.json'))
        ensure(info['fields']==NIGHT[mode] and info['replay'] and info['corrupt_rejected'], 'No preflight')
        if not (lab/'runs'/name).exists():
            subprocess.run([sys.executable,'-B','run.py','start','--dataset',
                            str(root/'datasets'/(STUDY if large else PANEL)), '--workspace',str(lab),
                            '--run',name,'--config','profiles/final.json'],cwd=root/'code'/name,
                           check=True,env=env)
        wait(lab,name,'result/cohort.json')
        audit(root, mode)


def evaluate(root):
    lab = root/'lab'
    small = [ARMS[k] for k in NIGHT if not k.endswith('large')]
    large = ARMS['night-p85-large']
    def call(module,*args):
        subprocess.run([sys.executable,'-B','-u','-m','research_protocol.'+module,str(root),*args],check=True)
    for fmt in ('whole','segments'):
        for name in small+[large]:
            wait(lab,name,'receipt.json')
            while not (root/'checks'/(name+'-payloads.json')).is_file():
                time.sleep(19)
            if fmt=='whole':
                call('assessment',name,'--whole-only')
            else:
                with slot(lab):
                    call('assessment',name)
            ref = FRESH if name==large else PILOT
            while not (root/'assessment'/ref/fmt/'summary.json').is_file():
                time.sleep(45)
            call('uncertainty',name+'-paired-'+fmt,ref,name,'--formats',fmt)
            if name==small[-1]:
                call('uncertainty','night14-common60-'+fmt+'-v1',PILOT,*small,'--formats',fmt)


if __name__ == '__main__':
    os.umask(0o077)
    root = Path(sys.argv[1]).resolve(strict=True)
    action = sys.argv[2]
    with lock(root/'checks'/('night14-'+action+'.lock')):
        {'generate':generate,'evaluate':evaluate}[action](root)
