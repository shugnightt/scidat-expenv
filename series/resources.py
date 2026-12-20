"""Local, best-effort resource measurements without a model import or network access.

    python -m series.resources --output studies/NAME/resources
    with monitor(study / "resources"):
        run_study()

Times are UTC. GPU percentages describe devices, cgroup counters describe the
shared session, and process-tree RSS can count shared pages more than once.
Sample maxima are lower bounds. memory.peak covers the cgroup's lifetime.
The inventory never records host names, mount paths, PIDs, arguments, free
text from run records, environment values or subprocess diagnostics.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from threading import Event, Thread
import time

from pipeline.io import canonical, identifier, write_bytes

try:
    import psutil
except ImportError:
    psutil = None


_INTERVAL = 5.0
_SYS = Path("/sys/fs/cgroup")


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _read(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _number(value):
    return int(value) if value and value.isdigit() else None


def _save(path, value):
    write_bytes(path, canonical(value) + b"\n")


def _cgroup():
    if platform.system() != "Linux":
        return None
    for line in _read(Path("/proc/self/cgroup")).splitlines():
        if line.startswith("0::"):
            path = _SYS / line[3:].lstrip("/")
            # Never follow a host-relative cgroup path out of the visible mount.
            if ".." not in path.parts and (path / "cpu.stat").is_file():
                return path
    return None


def _limits(group):
    if group is None:
        return None
    # Inspect visible ancestors because a leaf may itself be unlimited.
    quotas, memory, swap, high = [], [], [], []
    ancestor = group
    while True:
        line = _read(ancestor / "cpu.max").split()
        if len(line) == 2 and _number(line[0]) is not None and _number(line[1]):
            quotas.append(int(line[0]) / int(line[1]))
        for field, values in (("memory.max", memory), ("memory.swap.max", swap), ("memory.high", high)):
            value = _number(_read(ancestor / field))
            if value is not None:
                values.append(value)
        if ancestor == _SYS or ancestor.parent == ancestor:
            break
        ancestor = ancestor.parent
    return dict(version=2, cpu_quota_cores=min(quotas, default=None), memory_max_bytes=min(memory, default=None),
                memory_high_bytes=min(high, default=None), swap_max_bytes=min(swap, default=None),
                effective_cpus=_read(group / "cpuset.cpus.effective") or None)


def _fields(path, keys):
    data = {}
    for line in _read(path).splitlines():
        kv = line.split()
        if len(kv) == 2 and kv[0] in keys:
            data[kv[0]] = _number(kv[1])
    return data


def _usage(group):
    if group is None:
        return {}
    return dict(cpu=_fields(group / "cpu.stat", {"usage_usec", "nr_periods", "nr_throttled", "throttled_usec"}),
                memory_current_bytes=_number(_read(group / "memory.current")),
                memory_peak_bytes=_number(_read(group / "memory.peak")),
                memory_swap_bytes=_number(_read(group / "memory.swap.current")),
                memory_stat_bytes=_fields(group / "memory.stat", {"anon", "file", "kernel", "shmem"}),
                events=_fields(group / "memory.events", {"oom", "oom_kill", "max", "high"}))


def _cpu_delta(previous, current, seconds, quota):
    if seconds <= 0:
        return {}
    diff = {k: v - previous[k] for k, v in current.items()
            if v is not None and previous.get(k) is not None and v >= previous[k]}
    if "usage_usec" not in diff:
        return {}
    cores = diff["usage_usec"] / (1e6 * seconds)
    return dict(seconds=round(seconds, 3), busy_cores=round(cores, 4),
                quota_pct=round(100 * cores / quota, 2) if quota else None,
                throttled_usec=diff.get("throttled_usec"), throttled_periods=diff.get("nr_throttled"))


def _mount(path, mountinfo):
    """Keep only volume class indicators. A missing marker is not a storage guarantee."""
    best = (-1, {})
    for line in mountinfo.splitlines():
        cols = line.split()
        if len(cols) < 10 or "-" not in cols:
            continue
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), cols[4]))
        sep = cols.index("-")
        if not path.is_relative_to(mount) or len(mount.parts) <= best[0] or sep + 2 >= len(cols):
            continue
        fstype = cols[sep + 1]
        empty = "kubernetes.io~empty-dir" in cols[3] or "kubernetes.io~empty-dir" in cols[sep + 2]
        storage = "emptyDir" if empty else ("memory" if fstype in {"tmpfs", "ramfs"} else "unknown")
        best = len(mount.parts), dict(filesystem=fstype, storage=storage,
                                      persistent_after_recreation=False if storage != "unknown" else None)
    return best[1]


def _volumes(path):
    mounts = _read(Path("/proc/self/mountinfo")) if platform.system() == "Linux" else ""
    areas = {"study": path}
    if mounts:
        areas.update(home=Path.home(), tmp=Path("/tmp"), shm=Path("/dev/shm"))
    result, devices = {}, {}
    for label, place in areas.items():
        try:
            volume = devices.setdefault(place.stat().st_dev, len(devices))
            size = shutil.disk_usage(place)
            result[label] = dict(volume=volume, total_bytes=size.total, free_bytes=size.free,
                                 **_mount(place.resolve(), mounts))
        except OSError:
            result[label] = None
    return result


def _gpus():
    binary = shutil.which("nvidia-smi")
    if not binary:
        return {"status": "unavailable", "devices": []}
    query = "index,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu"
    try:
        proc = subprocess.run([binary, "--query-gpu=" + query, "--format=csv,noheader,nounits"],
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, timeout=1.5, check=True)
        devices = []
        for line in csv.reader(proc.stdout.splitlines(), skipinitialspace=True):
            if not line:
                continue
            i, name, driver, total, used, free, utilization, temp = (v.strip() for v in line)
            devices.append(dict(index=_number(i), name=name, driver=driver, total_mib=_number(total),
                                used_mib=_number(used), free_mib=_number(free),
                                utilization_pct=_number(utilization), temperature_c=_number(temp)))
        return {"status": "ok" if devices else "no_devices", "devices": devices}
    except (OSError, ValueError, csv.Error, subprocess.SubprocessError) as exc:
        return {"status": type(exc).__name__, "devices": []}


def _cuda_driver_limit():
    """Driver capability, distinct from the installed PyTorch runtime."""
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        reply = subprocess.run([binary, "--query", "--display=MEMORY"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, timeout=1.5, check=True, text=True)
        match = re.search(r"CUDA Version\s*:\s*([0-9.]+)", reply.stdout)
        return match[1] if match else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _host():
    system = platform.system()
    cpu_info = _read(Path("/proc/cpuinfo")) if system == "Linux" else ""
    model = re.search(r"^model name\s*:\s*([^\n]+)", cpu_info, flags=re.M)
    packages = {}
    for name in ("torch", "transformers", "numpy", "scipy", "wtpsplit", "psutil"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    try:
        memory = psutil.virtual_memory().total if psutil else None
    except (RuntimeError, OSError):
        memory = None
    try:
        swap = psutil.swap_memory().total if psutil and system == "Linux" else None
    except (RuntimeError, OSError):
        swap = None
    return dict(os=system, release=platform.release(), machine=platform.machine(),
                python=platform.python_version(), packages=packages, model=model[1] if model else None,
                logical_cpus=os.cpu_count(), affinity_count=affinity,
                physical_memory_bytes=memory, system_swap_bytes=swap, cuda_driver_limit=_cuda_driver_limit())


def _processes():
    if not psutil:
        return None, {}
    times, rss = {}, 0
    try:
        main = psutil.Process()
        nodes = [main, *main.children(recursive=True)]
    except (psutil.Error, RuntimeError, OSError):
        return None, {}
    for node in nodes:
        try:
            with node.oneshot():
                cpu = node.cpu_times()
                times[node.pid, node.create_time()] = cpu.user + cpu.system
                rss += node.memory_info().rss
        except (psutil.Error, RuntimeError, OSError):
            continue
    return dict(count=len(times), rss_sum_bytes=rss), times


class _Probe:
    def __init__(self, path):
        self.path = path
        self.group = _cgroup()
        self.limits = _limits(self.group)
        self.quota = (self.limits or {}).get("cpu_quota_cores")
        self.last_time = time.monotonic()
        self.last_cpu = _usage(self.group).get("cpu", {})
        self.last_process = _processes()[1]
        self.peak = {}

    def sample(self):
        now = time.monotonic()
        dt = now - self.last_time
        usage = _usage(self.group)
        cpu = usage.get("cpu", {})
        # A sampler's first tick can follow construction by only microseconds.
        usage["interval"] = _cpu_delta(self.last_cpu, cpu, dt, self.quota) if dt >= .1 else {}
        tree, times = _processes()
        if tree and dt >= .1:
            total = sum(max(0, v-self.last_process[k]) for k, v in times.items() if k in self.last_process)
            tree["busy_cores_surviving_processes"] = round(total / dt, 4)
        self.last_time, self.last_cpu, self.last_process = now, cpu, times
        size = shutil.disk_usage(self.path)
        gpu = _gpus()
        amounts = {"cgroup_memory_bytes": usage.get("memory_current_bytes"),
                   "cpu_cores": usage["interval"].get("busy_cores"), "tree_rss_bytes": (tree or {}).get("rss_sum_bytes")}
        for d in gpu["devices"]:
            for key in ("used_mib", "utilization_pct"):
                amounts[f"gpu_{d['index']}_{key}"] = d[key]
        for key, value in amounts.items():
            if value is not None:
                self.peak[key] = max(self.peak.get(key, 0), value)
        return dict(utc=_utc(), cgroup=usage, process_tree=tree, gpu=gpu,
                    free_disk_bytes=size.free, sampled_peaks=dict(self.peak))

    def passport(self):
        sample = self.sample()
        data = dict(schema=1, host=_host(), cgroup_limits=self.limits, volumes=_volumes(self.path),
                    notes=["GPU statistics cover the entire device, which may be shared.",
                           "Volumes with the same number share storage. Unknown persistence is not a guarantee.",
                           "CPU quota and RAM limits refer to visible cgroup ancestors. memory.peak is cumulative.",
                           "Process RSS may double-count shared pages. Sampled peaks can miss short spikes."],
                    **sample)
        stamp = data["utc"].replace(":", "").replace("-", "").split("+")[0] + "Z"
        _save(self.path / f"passport-{stamp}.json", data)
        _save(self.path / "passport.json", data)
        return data


def _bytes(path):
    """Logical file bytes, excluding links. No corpus content is opened."""
    if not path.exists() or path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for base, _, names in os.walk(path, followlinks=False):
        for name in names:
            f = Path(base) / name
            if not f.is_symlink():
                total += f.stat().st_size
    return total


class _Batches:
    def __init__(self, path):
        self.path = path
        self.study = path.parent
        self.root = self.study.parent.parent
        self.records, self.refresh = {}, {}

    def sample(self, final=False):
        state = self.study / "state.json"
        if not state.is_file():
            return {}
        data = json.loads(state.read_bytes())
        now = time.monotonic()
        stages = Counter()
        for batch in data.get("batches", []):
            run = identifier(batch["id"])
            status = batch["status"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", status):
                status = "unknown"
            directory = self.root / "runs" / run
            segment = self.study / "segments" / run
            segment_done = (segment / "run-receipt.json").is_file()
            old = self.records.get(run, {})
            if status != "done":
                progress = json.loads(_read(directory / "status.json") or "{}")
                stage = progress.get("stage") or "pending"
                if re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", stage):
                    stages[stage] += 1
            if (old.get("status") == status and old.get("segment_done") == segment_done
                    and (status == "done" and segment_done or (not final and now < self.refresh[run]))):
                continue
            sizes = dict(run_bytes=_bytes(directory), segments_bytes=_bytes(segment),
                         input_bytes=_bytes(self.root / "datasets" / run),
                         export_bytes=_bytes(self.root / "exports" / f"{run}.zip"))
            self.records[run] = dict(utc=_utc(), status=status, segment_done=segment_done,
                                     total_bytes=sum(sizes.values()), **sizes)
            self.refresh[run] = now + 30
        _save(self.path / "batches.json", self.records)
        return dict(stage_counts=dict(stages), batches=len(self.records),
                    total_batch_bytes=sum(r["total_bytes"] for r in self.records.values()))


def snapshot(path: Path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    probe = _Probe(path)
    time.sleep(0.25)
    return probe.passport()


def _collect(path, stop):
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe, batches = _Probe(path), _Batches(path)
        first = True
        while True:
            start = time.monotonic()
            try:
                sample = probe.passport() if first else probe.sample()
                first = False
                try:
                    sample.update(batches.sample())
                except Exception as exc:
                    sample["batch_error"] = type(exc).__name__
                with (path / "samples.jsonl").open("ab") as log:
                    log.write(canonical(sample) + b"\n")
                _save(path / "live.json", sample)
            except Exception as exc:
                _save(path / "error.json", dict(utc=_utc(), error=type(exc).__name__))
            if stop.wait(max(0, _INTERVAL - (time.monotonic()-start))):
                break
        batches.sample(final=True)
    except Exception as exc:
        # A monitoring failure must never interfere with the generation queue.
        try:
            _save(path / "error.json", dict(utc=_utc(), error=type(exc).__name__))
        except OSError:
            pass


@contextmanager
def monitor(path: Path):
    """Start a daemon sampler and keep the caller's exceptions and return path intact."""
    stop = Event()
    worker = Thread(target=_collect, args=(Path(path), stop), name="scidat-study-resources", daemon=True)
    try:
        worker.start()
    except RuntimeError:
        worker = None
    try:
        yield
    finally:
        stop.set()
        if worker is not None:
            worker.join(timeout=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(snapshot(args.output), indent=2))
