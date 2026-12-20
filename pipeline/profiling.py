"""Per-process monotonic spans with session-scoped identifiers and crash-readable journals."""
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
from html import escape
from itertools import count
import json
import math
import os
from pathlib import Path
import re
import threading
from time import perf_counter_ns
from uuid import uuid4

from .io import canonical, read, save, table, write_bytes

_current = ContextVar("scidat_profile_span", default=None)
_active = None
_NAME = re.compile(r"^[A-Za-z0-9_.:-]{1,100}$")
_SENSITIVE = re.compile(r"(password|credential|secret|api_key|access_token|authorization|prompt|payload|message|api_token)|^(raw|text|response|request|url|key|token)$", re.I)
_GROUP = ("name", "lang", "origin", "scope", "metric", "direction", "k", "stage")
_FIELDS = ("session_id", "attempt", *_GROUP, "completed", "errors", "unfinished",
           "inclusive_ns", "active_wall_ns", "same_thread_self_ns", "p50_ns", "p95_ns", "max_ns")


def enabled():
    return _active is not None


def clean_labels(values, secret):
    out = {}
    for key, value in values.items():
        if not isinstance(key, str) or not _NAME.fullmatch(key) or _SENSITIVE.search(key):
            continue
        if isinstance(value, str):
            if len(value) > 128 or not value.isprintable() or (secret and secret in value):
                continue
        elif type(value) not in (int, bool, type(None)) and not (type(value) is float and math.isfinite(value)):
            continue
        out[key] = value
    return out


class Recorder:
    def __init__(self, folder, attempt):
        self.session_id = uuid4().hex
        self.folder = Path(folder)
        self.attempt = attempt
        self.folder.mkdir(parents=True, exist_ok=True)
        self.file = (self.folder / f"session-{self.session_id}.jsonl").open("xb", buffering=0)
        self.lock = threading.Lock()
        self.next_id = count(1)
        self.secret = os.environ.get("LLM_API_KEY")
        self.last_sync = perf_counter_ns()
        self.write_ns = self.write_count = 0

    def emit(self, row):
        begin = perf_counter_ns()
        with self.lock:
            self.file.write(canonical({"session_id": self.session_id, **row}) + b"\n")
            if begin - self.last_sync >= 1_000_000_000:
                os.fsync(self.file.fileno())
                self.last_sync = perf_counter_ns()
            self.write_count += 1
            self.write_ns += perf_counter_ns() - begin

    @contextmanager
    def span(self, name, labels):
        if not _NAME.fullmatch(name):
            raise ValueError("Invalid profiling operation name")
        frame = _current.get()
        parent = frame if frame and frame[0] is self else None
        tags = {**parent[2], **labels} if parent else labels
        sid = next(self.next_id)
        common = {"span_id": sid, "parent_id": parent[1] if parent else None,
                  "thread_id": threading.get_ident(), "name": name}
        self.emit({**common, "type": "open", "registered_ns": perf_counter_ns(),
                   "labels": clean_labels(tags, self.secret)})
        token = _current.set((self, sid, tags))
        error = None
        start = perf_counter_ns()
        try:
            yield tags
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            end = perf_counter_ns()
            _current.reset(token)
            self.emit({**common, "type": "span", "start_ns": start, "end_ns": end,
                       "duration_ns": end - start, "status": "error" if error else "ok",
                       "error_type": error, "labels": clean_labels(tags, self.secret)})


def span(name, **labels):
    recorder = _active
    return recorder.span(name, labels) if recorder else nullcontext(labels)


def worker_span(name, start_ns, end_ns, pid, **labels):
    """Record a completed interval returned by a child using the same monotonic clock."""
    recorder = _active
    if recorder is None:
        return
    if not _NAME.fullmatch(name) or end_ns < start_ns or pid <= 0:
        raise ValueError("Invalid worker timing")
    frame = _current.get()
    parent = frame if frame and frame[0] is recorder else None
    tags = {**(parent[2] if parent else {}), **labels, "worker_pid": pid}
    common = dict(span_id=next(recorder.next_id), parent_id=parent[1] if parent else None,
                  thread_id=-pid, name=name, labels=clean_labels(tags, recorder.secret))
    recorder.emit({**common, "type": "open", "registered_ns": start_ns})
    recorder.emit({**common, "type": "span", "start_ns": start_ns, "end_ns": end_ns,
                   "duration_ns": end_ns-start_ns, "status": "ok", "error_type": None})


@contextmanager
def recording(folder, *, attempt=None):
    """One experiment per process, including its worker threads. Join workers before exit."""
    global _active
    if _active is not None:
        raise RuntimeError("A recording is already active in this process")
    rec = Recorder(folder, attempt)
    try:
        rec.emit({"type": "session_start", "schema_version": 1, "attempt": attempt, "pid": os.getpid(),
                  "utc": datetime.now(timezone.utc).isoformat(), "anchor_ns": perf_counter_ns()})
        _active = rec
        error = None
        try:
            yield rec
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            _active = None
            rec.emit({"type": "session_end", "status": "error" if error else "ok", "error_type": error,
                      "end_ns": perf_counter_ns(), "previous_write_count": rec.write_count,
                      "previous_write_wait_and_io_ns": rec.write_ns})
            os.fsync(rec.file.fileno())
    finally:
        rec.file.close()


def journal(path, completed=None):
    """Only a torn final record can be ignored. A malformed complete line is corruption."""
    header = footer = None
    pending = {}
    completed = {} if completed is None else completed
    resources = {}
    resource_errors = 0
    torn = False
    session_id = path.stem.removeprefix("session-")
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                torn = True
                break
            row = json.loads(line)
            if row["session_id"] != session_id or footer:
                raise ValueError(f"Invalid session structure in {path.name}")
            kind = row["type"]
            if kind == "session_start" and header is None:
                header = row
            elif header is None:
                raise ValueError(f"Missing session header in {path.name}")
            elif kind == "open":
                sid = row["span_id"]
                if sid in pending or sid in completed:
                    raise ValueError(f"Duplicate profiling span in {path.name}")
                pending[sid] = row
            elif kind == "span":
                opening = pending.pop(row["span_id"], None)
                if (opening is None or any(row[k] != opening[k] for k in ("name", "thread_id", "parent_id"))
                        or row["start_ns"] < opening["registered_ns"] or row["duration_ns"] < 0
                        or row["duration_ns"] != row["end_ns"] - row["start_ns"]):
                    raise ValueError(f"Invalid span boundary in {path.name}")
                completed[row["span_id"]] = row
            elif kind == "resource":
                bucket = resources.setdefault(row['stage'], dict(samples=0, rss_sum_peak_bytes=0, gpu_process_peak_bytes=None, gpu_status={}, sample_period_s=row['period_s']))
                bucket['samples'] += 1
                bucket['rss_sum_peak_bytes'] = max(bucket['rss_sum_peak_bytes'], row['rss_sum_bytes'])
                if row['gpu_process_bytes'] is not None:
                    bucket['gpu_process_peak_bytes'] = max(bucket['gpu_process_peak_bytes'] or 0, row['gpu_process_bytes'])
                status = row['gpu_status']
                bucket['gpu_status'][status] = 1 + bucket['gpu_status'].get(status,0)
            elif kind == 'resource_error':
                resource_errors += 1
            elif kind == "session_end":
                footer = row
            else:
                raise ValueError(f"Unexpected profiling event in {path.name}")
    if footer and (pending or torn):
        raise ValueError(f"Incomplete spans in closed session {path.name}")
    return ({"session_id": session_id, "start": header, "end": footer, "torn_last_line": torn,
             "status": footer["status"] if footer else "interrupted", "unfinished": len(pending), "sampled_resource_peaks_by_stage": resources, "resource_errors": resource_errors},
            completed, pending)


def union_ns(intervals):
    total = 0
    last = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, last))
        last = max(last, end)
    return total


def statistics(info, completed, pending):
    children = defaultdict(list)
    for row in completed.values():
        children[row["parent_id"], row["thread_id"]].append((row["start_ns"], row["end_ns"]))

    def group(row):
        return (row["name"], *(row["labels"].get(k, "") for k in _GROUP[1:]))

    observed, unfinished = defaultdict(list), defaultdict(int)
    for row in completed.values():
        observed[group(row)].append(row)
    for row in pending.values():
        unfinished[group(row)] += 1
    records = []
    for key in sorted(set(observed) | set(unfinished), key=str):
        rows = observed[key]
        lengths = sorted(r["duration_ns"] for r in rows)
        inclusive = sum(lengths)
        self_ns = inclusive
        for r in rows:
            lo, hi = r["start_ns"], r["end_ns"]
            intervals = children[r["span_id"], r["thread_id"]]
            self_ns -= union_ns((max(lo, a), min(hi, b)) for a, b in intervals if a < hi and b > lo)
        n = len(rows)
        records.append({"session_id": info["session_id"], "attempt": (info["start"] or {}).get("attempt"),
                        **dict(zip(_GROUP, key)), "completed": n, "errors": sum(r["status"]=="error" for r in rows),
                        "unfinished": unfinished[key], "inclusive_ns": inclusive,
                        "active_wall_ns": union_ns((r["start_ns"], r["end_ns"]) for r in rows),
                        "same_thread_self_ns": self_ns,
                        "p50_ns": lengths[(n-1)//2] if n else None,
                        "p95_ns": lengths[(95*n+99)//100-1] if n else None,
                        "max_ns": lengths[-1] if n else None})
    return records


def collect(folder):
    sessions, rows = [], []
    for path in sorted(Path(folder).glob("session-*.jsonl")):
        from .profile_store import session_summary
        info, operations = session_summary(path, journal, _GROUP)
        sessions.append(info)
        rows.extend(operations)
    return {"schema_version": 1, "clock": "time.perf_counter_ns", "sessions": sessions, "operations": rows}


def summarize(folder):
    """Materialize aggregates from closed or interrupted journals before archive construction."""
    data = collect(folder)
    save(folder / "summary.json", data)
    table(folder / "summary.csv", _FIELDS, data["operations"])


def render_profile(folder):
    summary = read(folder / "summary.json")
    rows = []
    for record in sorted(summary["operations"], key=lambda r: -r["inclusive_ns"]):
        tags = " / ".join(str(record[k]) for k in ("scope","lang","origin","metric","direction","k","stage") if record.get(k))
        cells = [str(record["attempt"]), record["name"], tags, str(record["completed"]),
                 str(record["errors"]), str(record["unfinished"])]
        for k in ("inclusive_ns", "active_wall_ns", "same_thread_self_ns", "p95_ns"):
            cells.append(f"{record[k]/1e9:.6f}" if record[k] is not None else "—")
        rows.append("<tr>" + "".join(f"<td>{escape(x)}</td>" for x in cells) + "</tr>")
    html = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>Время операций</title>
<style>body{font:16px/1.45 system-ui;margin:2rem;color:#173331}td,th{padding:.35rem .6rem;text-align:right;border-bottom:1px solid #ddd}td:nth-child(2){text-align:left}table{border-collapse:collapse}</style>
<h1>Время операций по сессиям</h1><p>Единица таблицы — секунда. Σ включает время дочерних операций.
Покрытие — длина объединения интервалов операции внутри сессии. Собственное время исключает завершённые
непосредственные дочерние интервалы того же потока. Параллельные запросы и вложенные строки могут перекрываться.
Интервал открытого при остановке вызова остаётся неизвестным. P95 — ближайший ранг.
Идентификаторы окон, документов и параметры доступны в исходном журнале.</p>
<p><a href="summary.csv">CSV</a> · <a href="summary.json">JSON</a></p>
<table><tr><th>Попытка</th><th>Операция</th><th>Срез</th><th>Вызовы</th><th>Ошибки</th><th>Открытые</th><th>Σ, с</th><th>Покрытие, с</th><th>Собственное, с</th><th>P95, с</th></tr>"""
    resources = []
    for session in summary['sessions']:
        for stage, values in sorted(session.get('sampled_resource_peaks_by_stage', {}).items()):
            gpu = values['gpu_process_peak_bytes']
            resources.append(f"<tr><td>{session['start']['attempt']}</td><td>{escape(stage)}</td><td>{values['samples']}</td>"
                             f"<td>{values['rss_sum_peak_bytes']/1048576:.1f}</td><td>{'—' if gpu is None else format(gpu/1048576,'.1f')}</td></tr>")
    memory = ('</table><h2>Наблюдавшиеся пики памяти</h2><p>Опрос раз в 2 с. RSS суммируется по дереву процессов и может учитывать общие страницы несколько раз. GPU — занятая память процессов, которые удалось сопоставить с запуском. Пропуски и результаты сопоставления сохранены в JSON.</p><table><tr><th>Попытка</th><th>Этап</th><th>Замеры</th><th>RAM, МиБ</th><th>GPU, МиБ</th></tr>' + ''.join(resources))
    write_bytes(folder / "report.html", (html + "".join(rows) + memory + "</table></html>").encode())
