"""Serialize the *additional* full measurements and segment passes on the single GPU."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil
import subprocess
import time


@contextmanager
def slot(workspace):
    with (workspace/'.runtime/night14-measure.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        started = time.monotonic()
        while True:
            mem = dict(s.split() for s in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
            free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                                                '--format=csv,noheader,nounits'], text=True).splitlines()[0])
            fit = workspace.parent/'paired-transfer-measured-260-v1/v2-20261212087/fit.json'
            if (free >= 9000 and int(mem['anon']) < 22*2**30 and shutil.disk_usage(workspace).free > 42*2**30
                    and (fit.is_file() or time.monotonic()-started > 3600)):
                break
            time.sleep(40)
        yield
