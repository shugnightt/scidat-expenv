"""Audit an exceptional client interruption without rewriting a single checkpoint."""
from datetime import datetime
from pathlib import Path

from generation.records import read_record
from pipeline.io import filehash, read
from .replication import ensure


def check_sessions(before, sessions, pending, ended, n):
    sessions = sorted(sessions, key=lambda x:x["started_at"])
    ensure(len(sessions)==2, "Expected exactly one restart")
    a,b = sessions
    parse = datetime.fromisoformat
    ensure(a["session_id"] == before["session_id"] == pending["session_id"] and
           a["status"] == before["status"] == "running" and b["status"] == "complete" and
           a["session_id"] != b["session_id"] and
           a["attempts_started"] == before["attempts_started"] == n and b["attempts_started"] == 1
           and a["documents_done"] == before["documents_done"] == 119
           and a["documents_total"] == b["documents_done"] == b["documents_total"] == 120
           and b["peak_active_requests"] == 1 and not b["active_requests"] and not b["open_streams"]
           and a["active_requests"] == before["active_requests"] == 1 and not a["open_streams"]
           and not before["open_streams"] and a["peak_active_requests"] <= 20
           and parse(a["started_at"]) <= parse(pending["started_at"]) <= parse(before["updated_at"])
           <= parse(a["updated_at"]) <= parse(ended) < parse(b["started_at"]) <= parse(b["updated_at"]),
           "Session chronology or recovery counters")
    return b


def interrupted_article(root, base, expected):
    receipt = root/"day15/interrupt43.json"
    ensure(filehash(receipt) == expected, "Unpinned interruption")
    data = read(receipt)
    old = data["files"]
    pending = data["pending"]
    docs = base/"generation/documents"
    attempts = sorted(docs.glob("*/*/attempt-*.json"))
    original = [f for f in attempts if f.name == "attempt-000001.json"]
    requests = list(docs.glob("*/*/request.json"))
    paths = original + requests + [base/"generation/snapshot.json"]
    ensure(data["ports"] == [["tcp",53,"01"]] and len(requests)==len(original)==227
           and len(attempts)==228 and {str(f.relative_to(base)):filehash(f) for f in paths}==old,
           "Any drift in the original attempts, requests or snapshot")
    second = check_sessions(data["session"], [read(f) for f in (base/"generation/sessions").glob("*.json")],
                            pending, data["ts"], len(original))
    more, = set(attempts) - set(original)
    first = more.with_name("attempt-000001.json")
    retry = read_record(more)
    ensure(more.parent.name=="article" and more.name=="attempt-000002.json"
           and read_record(first)==pending and pending["state"]=="started" and pending["attempt"]==1
           and retry["session_id"]==second["session_id"] and retry["stage_sha256"]==pending["stage_sha256"]
           and retry["attempt"]==2 and retry["state"]=="succeeded"
           and second["started_at"] <= retry["started_at"] <= retry["finished_at"] <= second["updated_at"],
           "Unexpected successor")
    for f in original:
        attempt = read_record(f)
        ensure(attempt["session_id"]==pending["session_id"] and
               (attempt["state"]=="succeeded" if f!=first else attempt==pending), "Other restart")
    return pending, dict(proof=expected, verified_files=len(paths), successor=filehash(more),
                         verifier=filehash(Path(__file__)))
