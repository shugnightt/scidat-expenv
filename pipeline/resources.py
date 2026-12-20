"""Sample resident memory of the run's process tree without importing a model runtime."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
from threading import Event, Thread
from time import perf_counter_ns


@contextmanager
def resource_samples(recorder, stage, gpu, period=2.0):
    import psutil
    main = psutil.Process()
    nvidia = shutil.which('nvidia-smi') if gpu else None
    stop = Event()

    def sample():
        nodes = [main, *main.children(recursive=True)]
        resident = 0
        pids = set()
        for node in nodes:
            try:
                resident += node.memory_info().rss
                pids.add(node.pid)
                # NVML may expose host PIDs rather than PID namespace IDs.
                status = Path('/proc') / str(node.pid) / 'status'
                for line in status.read_text().splitlines():
                    if line.startswith('NSpid:'):
                        pids.update(map(int,line.split()[1:]))
                        break
            except (psutil.Error, OSError, ValueError):
                continue
        device_bytes = None
        query_status = 'unavailable' if gpu else 'disabled'
        if nvidia:
            try:
                reply = subprocess.run([nvidia, '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=3)
                rows = [line.split(',') for line in reply.stdout.splitlines() if line.strip()]
                matched = [int(memory.strip()) for pid,memory in rows if int(pid.strip()) in pids]
                if matched or not rows:
                    device_bytes = sum(matched)*1024**2
                    query_status = 'matched' if matched else 'no_active_gpu_processes'
                else:
                    query_status = 'no_matching_pid'
            except (OSError, ValueError, subprocess.SubprocessError):
                query_status = 'query_failed'
        recorder.emit(dict(type='resource', observed_ns=perf_counter_ns(), stage=stage(), rss_sum_bytes=resident, gpu_process_bytes=device_bytes, gpu_status=query_status, process_count=len(nodes), period_s=period))

    def loop():
        while not stop.is_set():
            try:
                sample()
            except (OSError, psutil.Error) as exc:
                recorder.emit(dict(type='resource_error', error_type=type(exc).__name__, observed_ns=perf_counter_ns()))
            if stop.wait(period):
                break
    thread = Thread(target=loop,daemon=True,name='scidat-resource-sampler')
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
