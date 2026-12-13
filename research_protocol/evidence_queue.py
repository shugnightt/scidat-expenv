"""Conditional execution of the previously frozen brief experiment after primary acceptance."""
import os
from pathlib import Path
import subprocess
import sys
import time

from pipeline.io import filehash, lock, read
from .materialize import ARMS
from .night_gate import slot
from .night_repeat import verified, CONTROL as REPEAT
from .panel import PANEL, ensure
from .replication import PILOT, CONTROL, FRESH

NAME=ARMS['evidence']


def validate(root):
    checkout=root/'code'/NAME
    source=read(root/'checks'/(NAME+'-code.json'))
    pre=read(root/'checks'/(NAME+'-preflight.json'))
    ensure(source['source'].startswith('831016d') and source['git_head']==subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=checkout,text=True).strip(), 'Checkout drift')
    ensure(not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=checkout),
           'Modified source')
    ensure(filehash(checkout/'prompts/pair.json')==source['pair'] and
           filehash(checkout/'profiles/final.json')==source['profile'] and pre['fresh']==60 and
           filehash(root/'datasets'/PANEL/'manifest.json')==pre['panel_sha256'] and pre['replay']
           and pre['corrupt_rejected'] and pre['checked_inputs']==60,'Plan drift')
    print('validated',NAME,pre['panel_sha256'],flush=True)


def run(root):
    lab=root/'lab'
    validate(root)
    ok=root/'primary-whole-260-v1/agreement.json'
    print('waiting for primary agreement and completion of the seven writer arms',flush=True)
    while not ok.is_file():
        time.sleep(40)
    gate=read(ok)
    ensure(set(gate)=={FRESH,CONTROL} and all(x['differences'] and not any(x['differences'].values())
           for x in gate.values()),'Primary measurements disagree')
    for name in (CONTROL,FRESH):
        ensure((lab/'runs'/name/'receipt.json').is_file(), 'No parent receipt')
    verified(root,REPEAT)
    validate(root)
    env=dict(os.environ,SCIDAT_PARENT_WORKSPACE=str(lab))
    def call(module,*args):
        subprocess.run([sys.executable,'-B','-u','-m','research_protocol.'+module,str(root),*args],
                       env=env,check=True)
    with slot(lab):
        if not (lab/'runs'/NAME/'receipt.json').exists():
            subprocess.run([sys.executable,'-B','run.py','start','--dataset',str(root/'datasets'/PANEL),
                            '--workspace',str(lab),'--run',NAME,'--config','profiles/final.json',
                            '--foreground'],env=env,cwd=root/'code'/NAME,check=True)
        call('assessment',NAME,'--whole-only')
    call('brief_contrast','--archives')
    call('uncertainty','night14-brief-whole-v1',PILOT,NAME,'--formats','whole')
    # The reader is diagnostic. Its failure must not block measurement of all segments.
    reader=subprocess.Popen([sys.executable,'-B','-u','-m','research_protocol.purpose_reader',
                             str(root),'evidence','--read'],env=env)
    with slot(lab):
        call('assessment',NAME)
    call('uncertainty','night14-brief-segments-v1',PILOT,NAME,'--formats','segments')
    ensure(reader.wait()==0,'Review incomplete')
    call('purpose_outcomes','evidence','--archives')
    call('brief_contrast','--reads','--archives')


if __name__=='__main__':
    os.umask(0o077)
    root=Path(sys.argv[1]).resolve(strict=True)
    with lock(root/'checks'/'night14-brief.lock'):
        run(root)
