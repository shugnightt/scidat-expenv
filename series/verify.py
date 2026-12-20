"""Independent request reconstruction and read-only delivery checks.

Read the full result directory, never contact the generator. Archive integrity,
membership after measurement and the scientific analysis are separate checks.
"""
from collections import Counter
from datetime import datetime
import math
from pathlib import Path
import re

from generation.limits import effective
from generation.protocol import ANSWER_LIMIT, PAIR_PATH, STAGES, request, settings, source_inventory, validate_pair
from generation.records import digest, load, read_record
from generation.runner import exhaustion_reason
from generation.study_screening import admission, summary_length_screening
from pipeline.io import filehash, hexdigest


def _check(condition, detail):
    if not condition:
        raise ValueError(f"Generation audit: {detail}")


def _expected(pair, doc, stage, summary):
    """Deliberately independent of the production renderer."""
    form = pair[stage][doc["lang"]]
    material = doc["text"] if stage == "summary" else summary
    body = form["text"].replace("{text}", material)
    payload = dict(model="deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
                   stream=True, stream_options={"include_usage": True},
                   reasoning_effort="low", seed=42, chat_template_kwargs={"thinking": True},
                   messages=[{"role": "system", "content": form["system"]},
                             {"role": "user", "content": body}])
    if stage == "article":
        payload["max_completion_tokens"] = 65536
    return payload


def _policy():
    cfg = settings({})
    _check(cfg["concurrency"] == 20 and cfg["timeout_seconds"] == cfg["retry_max_seconds"] == 60
           and cfg["stream_deadline_seconds"] == 7200 and cfg["retry_initial_seconds"] == 2
           and cfg["max_attempts"] == 6 and cfg["max_answers_per_stage"] == ANSWER_LIMIT == 11,
           "transport or answer budget")
    pair = load(PAIR_PATH)
    validate_pair(pair)
    _check(pair.get("word_hint") is False, "unexpected placeholder policy")
    return cfg, pair


def preflight(sources: list[dict]) -> int:
    """Compare both outgoing messages on each document before the first POST."""
    cfg, pair = _policy()
    _check(bool(source_inventory(sources)), "empty source inventory")
    for doc in sources:
        for stage in STAGES:
            brief = None if stage == "summary" else "<content>marker</content><profile>test</profile>"
            wire = request(cfg, pair[stage], stage, doc, brief)
            _check(digest(wire) == digest(_expected(pair, doc, stage, brief)), "request renderer")
    return len(STAGES) * len(sources)


def _sessions(folder, cfg, n):
    sessions = {}
    for path in sorted(folder.glob("*.json")):
        row = load(path)
        key = row["session_id"]
        _check(re.fullmatch(r"[a-f0-9]{32}", key) and path.stem == key and key not in sessions, "session ID")
        _check(row["transport_limits"] == effective(cfg) and row["documents_total"] == n, "session policy")
        _check(row["status"] in ("starting", "running", "failed", "complete"), "unknown session state")
        _check(0 <= row["open_streams"] <= row["active_requests"] <= row["peak_active_requests"]
               and row["open_streams"] <= row["peak_open_streams"] <= row["peak_active_requests"] <= cfg["concurrency"]
               and row["peak_active_requests"] <= row["attempts_started"], "request concurrency")
        if row["status"] in ("failed", "complete"):
            _check(row["active_requests"] == row["open_streams"] == 0, f"session still open {key}")
        if row["status"] == "complete":
            _check(row["documents_done"] == n and row["queued_stages"] == 0 and not row["error"], "incomplete session")
        sessions[key] = row
    _check(sessions and any(s["status"] == "complete" for s in sessions.values()), "no complete session")
    completed = max(datetime.fromisoformat(s["started_at"]) for s in sessions.values() if s["status"] == "complete")
    for row in sessions.values():
        if row["status"] in ("starting", "running"):
            _check(datetime.fromisoformat(row["updated_at"]) < completed, "no later recovery session")
    return sessions


def _stage(folder, sid, doc, stage, snap, sessions, summary, journals):
    path = folder / stage
    body = _expected(snap["pair"], doc, stage, summary)
    signature = digest(dict(snapshot_sha256=digest(snap), source_id=sid, stage=stage, request_sha256=digest(body)))
    expected = dict(source_id=sid, stage=stage, stage_sha256=signature, payload=body)
    _check(digest(read_record(path / "request.json")) == digest(expected), f"payload {sid} {stage}")
    attempts = sorted(path.glob("attempt-*.json"))
    _check(attempts and {p.name for p in path.iterdir()} == {"request.json", *(p.name for p in attempts)},
           f"missing or extra records {sid} {stage}")
    accepted, reason, answers = None, None, 0
    failures = Counter()
    for i, file in enumerate(attempts, 1):
        a = read_record(file)
        state, session = a["state"], a["session_id"]
        _check(a["stage_sha256"] == signature and a["attempt"] == i and file.name == f"attempt-{i:06d}.json"
               and session in sessions and accepted is None and answers < ANSWER_LIMIT
               and failures[session] < snap["config"]["max_attempts"], f"inconsistent attempt {file.name}")
        _check(state in ("failed", "rejected", "succeeded"), f"unresolved attempt {sid} {stage} {i}")
        _check(a["started_at"] and a["finished_at"] and math.isfinite(a["duration_seconds"])
               and a["duration_seconds"] >= 0, "missing attempt timing")
        event = dict(source_id=sid, lang=doc["lang"], stage=stage, i=i, state=state,
                     session_id=session, reason=a.get("reason"), error_kind=None)
        if "request_slot" in a:
            slot = a["request_slot"]
            if not snap["synthetic"] and slot is not None:
                _check(type(slot) is int and 0 <= slot < 20, "invalid request slot")
            event.update(request_slot=slot, started_at=a["started_at"], finished_at=a["finished_at"])
        if state == "failed":
            error = a["error"]
            _check("response" not in a and "reason" not in a and error["kind"]
                   and type(error["retryable"]) is bool, "damaged transport record")
            failures[session] += 1
            event.update(error_kind=error["kind"], http_status=error["http_status"],
                         retryable=error["retryable"], retry_after_seconds=error["retry_after_seconds"],
                         provider_code=error["provider_code"])
        else:
            answers += 1
            response = a["response"]
            meta = response["meta"]
            status = {"stop": "complete", "length": "incomplete"}.get(meta["finish_reason"], "unknown")
            _check("error" not in a and meta["status"] == status
                   and meta["max_completion_tokens"] == body.get("max_completion_tokens")
                   and " ".join(response["raw"].split()) == response["normalized"], "response metadata")
            _check((meta.get("model") == "synthetic") == snap["synthetic"], "simulation mismatch")
            reason = admission(stage, response, doc, summary_length_screening)
            _check(a.get("reason") == reason and state == ("rejected" if reason else "succeeded"),
                   f"incorrect admission {sid} {stage} {i}")
            if not reason:
                accepted = response
        journals.append(event)
    if accepted is None:
        _check(answers == ANSWER_LIMIT and reason and state == "rejected", f"premature loss {sid} {stage}")
        return None, exhaustion_reason(stage, reason)
    return accepted, None


def _verify(result):
    from pipeline.iteration import sources_from

    cfg, pair = _policy()
    conditions = load(result / "conditions.json")
    manifest, docs = sources_from(result / "input")
    root = result / "generation"
    snap = read_record(root / "snapshot.json")
    impl = conditions["implementation"]
    _check(digest(conditions["settings"]) == conditions["settings_sha256"]
           and conditions["dataset_manifest_sha256"] == digest(manifest)
           and conditions["dataset_id"] == manifest["dataset_id"], "frozen conditions")
    _check(snap["schema"] == 1 and snap["config"] == conditions["settings"]["generation"] == cfg
           and snap["synthetic"] is conditions["synthetic"] and type(snap["synthetic"]) is bool
           and snap["sources"] == source_inventory(docs), "snapshot or inventory mismatch")
    _check(snap["pair_sha256"] == digest(pair) and snap["pair"] == pair
           and pair == load(result / "implementation/prompts/pair.json"), "template drift")
    code = {Path(p).name: value for p, value in impl.items()
            if p.startswith("generation/") and p.endswith(".py") and not Path(p).name.startswith("test_")}
    _check(code and snap["generation_code_sha256"] == code, "generation code drift")
    for name in ["prompts/pair.json", "generation/defaults.json", *("generation/" + p for p in code)]:
        _check(filehash(result / "implementation" / name) == impl[name], f"implementation changed {name}")

    sessions = _sessions(root / "sessions", cfg, len(docs))
    cohort = load(result / "cohort.json")
    rows = {r["source_id"]: r for r in cohort}
    _check(len(rows) == len(cohort) == len(docs) and set(rows) == {s["source_id"] for s in docs}, "cohort IDs")
    _check({p.name for p in (root / "documents").iterdir()} == {hexdigest(k.encode()) for k in rows}, "document set")
    journals, losses, usable = [], [], {"ru": 0, "en": 0}
    for doc in docs:
        sid, lang = doc["source_id"], doc["lang"]
        row = rows[sid]
        folder = root / "documents" / hexdigest(sid.encode())
        _check(row["source_path"] == "input/" + doc["path"] and row["lang"] == lang
               and row["source_sha256"] == doc["sha256"] and row["source_chars"] == len(doc["text"])
               and row["duplicate_group"] == doc.get("duplicate_group")
               and row["prompts_version"] == pair["id"], f"cohort linkage {sid}")
        brief, reason = _stage(folder, sid, doc, "summary", snap, sessions, None, journals)
        text = brief["normalized"] if brief else ""
        _check(row["summary_chars"] == len(text) and row["summary_meta"] == (brief["meta"] if brief else None)
               and row["summary_screening"] == (summary_length_screening(doc["text"], text) if brief else None),
               f"summary mismatch {sid}")
        _check({p.name for p in folder.iterdir()} == (set(STAGES) if brief else {"summary"}), "unexpected stages")
        article = None
        if brief:
            article, reason = _stage(folder, sid, doc, "article", snap, sessions, text, journals)
        _check(row["reason"] == reason, f"terminal reason {sid}")
        if reason:
            _check(row["status"] == "excluded" and row["generated_chars"] == 0 and row["article_path"] is None
                   and row["article_sha256"] is None and row["article_meta"]["status"] == "not_generated", "loss")
            losses.append(dict(source_id=sid, lang=lang, reason=reason))
        else:
            data = article["normalized"].encode()
            _check(row["status"] == "ok" and row["article_path"] == f"corpus/{sid}.txt"
                   and (result / row["article_path"]).read_bytes() == data and row["article_sha256"] == hexdigest(data)
                   and row["generated_chars"] == len(article["normalized"]) and row["article_meta"] == article["meta"],
                   f"published text {sid}")
            usable[lang] += 1
    counts = Counter(j["session_id"] for j in journals)
    interrupted = []
    for k, s in sessions.items():
        if s["status"] in ("starting", "running"):
            # A crash can leave a stale session heartbeat despite a fully written
            # attempt. All of its stage records were checked above, including the
            # prohibition on unresolved starts. Never reconstruct a missing peak.
            _check(counts[k] >= s["attempts_started"], f"partial recovered journal {k}")
            interrupted.append(k)
            continue
        _check(counts[k] == s["attempts_started"] and (counts[k] == 0 or s["peak_active_requests"] > 0),
               f"attempt total {k}")
    tally = Counter(j["stage"] + "_" + j["state"] for j in journals)
    tally.update(j["reason"] for j in journals if j["state"] == "rejected")
    return dict(counts=dict(tally), peak=max(s["peak_active_requests"] for s in sessions.values()),
                peak_exact=not interrupted, interrupted_sessions=interrupted, synthetic=snap["synthetic"],
                attempts=len(journals), usable=usable, losses=losses, journals=journals)


def verify_generation(result: Path) -> dict:
    """Check all stages and files; usable counts are before measurement exclusions."""
    try:
        return _verify(Path(result))
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Invalid generation evidence: {exc}") from exc
