"""Audit only. Run under the immutable generation checkout of one complete cohort."""
from collections import Counter
import os
from pathlib import Path
import re
import sys

from generation import runner
from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, read, save
from pipeline.iteration import sources_from


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def flag(summary, screen):
    """Attention flags only. A compact but informative assignment is allowed."""
    flags = []
    if screen["blocks_status"] != "ok":
        flags.append("fallback")
    if len(re.findall(r"[^\W\d_]+", summary)) < 25:
        flags.append("brief_under_25_words")
    if re.search(r"(?i)(?:профиль|profile)\s*[:.]?\s*\Z", summary):
        flags.append("terminal_profile_marker")
    return flags


def verify(name):
    from generation.study_render import payload_for
    from generation.study_screening import summary_length_screening
    root = Path(os.environ["R"])
    checkout = root/"code"/name
    folder = root/"lab/runs"/name/"result"
    gen = folder/"generation"
    snap = read_record(gen/"snapshot.json")
    signature = digest(snap)
    require(not snap["synthetic"] and Path(runner.__file__).resolve().parent == checkout/"generation"
            and Path.cwd() == checkout, "Not the generation checkout")
    files = {f.name:filehash(f) for f in (checkout/"generation").glob("*.py")
             if not f.name.startswith("test_")}
    require(files == snap["generation_code_sha256"], "Generation source changed")
    pair, cfg = snap["pair"], snap["config"]
    require(pair == read(checkout/"prompts/pair.json") and digest(pair) == snap["pair_sha256"]
            and cfg["concurrency"] == 20 and cfg["seed"] == 42
            and cfg["reasoning_effort"] == cfg["article_reasoning_effort"] == "low"
            and cfg["author_caps"] == {"ru":65536, "en":32768}, "Unexpected generation settings")
    cohort = read(folder/"cohort.json")
    members = {d["source_id"]:d for d in cohort}
    _, sources = sources_from(folder/"input")
    require(len(sources) == len(cohort) == len(members), "Different assignments")
    checked, details, requests, attempts = Counter(), {}, set(), set()
    for doc in sources:
        lang, sid = doc["lang"], doc["source_id"]
        target = members.pop(sid)
        body = doc["text"]
        require(target["lang"] == lang and target["source_sha256"] == doc["sha256"]
                == hexdigest(body.encode()), "Different input")
        row, notes, stages = {}, {}, []
        for stage in (("summary", "opening", "article") if lang == "ru" else ("summary", "article")):
            base = gen/"documents"/hexdigest(sid.encode())/stage
            payload = payload_for(runner.request, cfg, pair, stage, doc, row)
            key = digest(dict(snapshot_sha256=signature, source_id=sid, stage=stage,
                              request_sha256=digest(payload)))
            req = base/"request.json"
            require(read_record(req) == dict(source_id=sid,stage=stage,stage_sha256=key,payload=payload),
                    "Request differs from the original source or prior accepted response")
            require(payload["reasoning_effort"] == "low" and payload["seed"] == 42 and
                    payload["model"] == cfg["model"] and "temperature" not in payload and
                    "top_p" not in payload and len(payload["messages"]) == 2 and
                    payload.get("max_completion_tokens") ==
                    (None if stage == "summary" else cfg["author_caps"][lang]), "Request parameters")
            requests.add(req)
            checked[lang+"/"+stage] += 1
            journals = sorted(base.glob("attempt-*.json"))
            require(journals, "Unsent request")
            stages.append(dict(stage=stage, request=filehash(req), attempts=[filehash(p) for p in journals]))
            answers = 0
            ok = False
            for i, p in enumerate(journals, 1):
                a = read_record(p)
                require(not ok and a["stage_sha256"] == key and a["attempt"] == i and
                        a["state"] in ("failed", "rejected", "succeeded"), "Invalid response chain")
                attempts.add(p)
                if a["state"] == "failed":
                    checked["transport"] += 1
                    continue
                answers += 1
                resp = a["response"]
                reason = runner.delivery_reason(stage, resp, doc, summary_length_screening,
                                                row.get("opening"))
                ok = a["state"] == "succeeded"
                require(answers <= 6 and reason == a.get("reason") and ok == (reason is None)
                        and resp["normalized"] == " ".join(resp["raw"].split()),
                        "Inconsistent response or admission")
                if not ok:
                    continue
                row[stage] = resp["normalized"]
                if stage == "summary":
                    brief = row[stage]
                    report = summary_length_screening(body, brief)
                    require(report["reason"] is None, "Screening mismatch")
                    notes = dict(chars=len(brief), sha256=hexdigest(brief.encode()),
                                 flags=flag(brief, report), screening=report)
                    for f in notes["flags"]:
                        checked[lang+"/"+f] += 1
            if not ok:
                require(answers == 6 and target["status"] == "excluded", "Incorrect abandonment")
                break
        require(("article" in row) == (target["status"] == "ok"), "Missing final answer")
        details[sid] = dict(lang=lang, h=doc["sha256"], g=target.get("article_sha256"),
                            summary=notes, stages=stages)
    require(not members and requests == set((gen/"documents").glob("*/*/request.json")) and
            attempts == set((gen/"documents").glob("*/*/attempt-*.json")), "Unaccounted files")
    report = dict(name=name, code=filehash(Path(__file__)), design=signature,
                  cohort=filehash(folder/"cohort.json"), counts=dict(checked),
                  requests=len(requests), attempts=len(attempts), details=details)
    destination = Path(os.environ["F"])/"final18-wire-v1"/(name+".json")
    if destination.exists():
        require(read(destination) == report, "Changed evidence")
    else:
        save(destination, report)
    print("wire", name, len(requests), len(attempts), dict(checked), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    require(re.fullmatch(r"final18-(?:pilot|b(?:0[1-9]|1[0-9]|20))-v1", sys.argv[1]), "Unregistered ID")
    verify(sys.argv[1])
