"""Preserve the direct article verification in the complete coverage comparison."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from pipeline.io import filehash, lock
from pipeline.segment_source import documents
from .extract_anchor import FIRST, BASE, INHERIT, DIRECT
from .participation import compute, VERSION
from .replication import ensure, seal
from .segment_extracted import TOOL, build

READ = """from pathlib import Path
import json, sys
from pipeline.segment_source import documents, open_parent
with open_parent(Path(sys.argv[1])) as parent:
    print(json.dumps([parent.lineage, documents(parent)]))
"""


def resolved(parent, proof):
    if parent.run_id != DIRECT:
        return documents(parent)
    lineage, roster = proof
    ensure(lineage == parent.lineage and len(roster) == 240 and
           all(d['parent_run_id'] == DIRECT for d in roster), 'Wrong direct archive')
    return roster


def run(root):
    view = root/'code'/TOOL
    build(root,root/'code'/DIRECT,view)
    proof = json.loads(subprocess.check_output(
        [sys.executable,'-B','-c',READ,str(root/'lab/exports'/(DIRECT+'.zip'))], cwd=view))
    summary = compute(root,[FIRST,BASE,INHERIT,DIRECT],lambda parent: resolved(parent,proof))
    summary.update(reader=filehash(root/'checks'/(TOOL+'.json')), audit=filehash(Path(__file__)))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root = parser.parse_args().root.resolve(strict=True)
    ensure(Path(os.environ["SCIDAT_PARENT_WORKSPACE"]).resolve(strict=True)==root/'lab','Workspace')
    os.umask(0o077)
    target = root/'assessment'/VERSION/'extract50-v1'
    with lock(target/'.lock'):
        seal(target/'summary.json',run(root))
