"""Verify first-admissible deliveries in a finished replay checkout, entirely offline.

Run from the private checkout after ZIP publication, independently of assessment:
python -B -m research_protocol.replay_audit ROOT replay16-v42-80-v1
An older checkout may invoke this file by absolute path from the same directory.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _forbid(*args, **kwargs):
    raise ValueError("Offline audit cannot start work or write a checkpoint")


def _restore(runner, generation, sources, config, synthetic):
    """Use the implementation that produced the archive. Never call generate()."""
    _check(getattr(runner, "MAX_REPLAY_ANSWERS", None) == 6, "Missing replay admission policy")

    class ReadOnly(runner.Session):
        enqueue = _forbid

        def update(self, status, error=None):
            # Session.run normally writes an extra session file, even on a cache hit.
            if status == "complete":
                _check(self.done == len(self.sources), "Incomplete restoration")

        def schedule(self, executor):
            _check(not (self.active or self.queued()), "Unfinished generation")

    with ExitStack() as guard:
        for symbol in ("save", "write_record", "consume", "Redup", "Synthetic"):
            guard.enter_context(patch.object(runner, symbol, _forbid))
        guard.enter_context(patch.object(runner.Stage, "run", _forbid))
        frozen = runner.freeze(generation, config, runner.source_inventory(sources), synthetic)
        # Stage.prepare checks every rendered request, attempt index, state and
        # reason again, including earlier rejections and the V57 opening.
        session = ReadOnly(sources, generation, config, frozen, None, _forbid)
        rows = session.run()
    _check(len(rows) == len(sources) and all(r["status"] == "ok" for r in rows),
           "Unsuccessful restored pair")
    return frozen, {r["source_id"]: r for r in rows}


def _breaks(counter, text):
    crlf = text.count("\r\n")
    lf, cr = text.count("\n") - crlf, text.count("\r") - crlf
    counter.update(texts=1, multiline=int(bool(lf + cr + crlf)), lf=lf, cr=cr, crlf=crlf,
                   blank_line=int(bool(re.search(r"\n[ \t]*\n", text.replace("\r\n", "\n").replace("\r", "\n")))))


def _inventory(parent, result):
    """open_parent has already verified the full ZIP against its external receipt."""
    expected = {p for p in parent.files if p.startswith("generation/")}
    local = {p.relative_to(result).as_posix() for p in (result / "generation").rglob("*.json")}
    _check(local == expected, "Local and archived journal inventories differ")
    for name in sorted(expected | {"cohort.json", "input/manifest.json", "conditions.json"}):
        path = result / name
        _check(path.resolve(strict=True) == path and
               _sha(path.read_bytes()) == parent.files[name]["sha256"], "Local evidence differs from ZIP")
    return expected


def _sessions(parent, names, n):
    sessions = {}
    for path in sorted(names):
        if not path.startswith("generation/sessions/"):
            continue
        item = parent.json(path)
        sid = item["session_id"]
        _check(re.fullmatch("[0-9a-f]{32}", sid) and path == "generation/sessions/" + sid + ".json"
               and item["status"] in ("starting", "running", "failed", "complete")
               and item["documents_total"] == n
               and 0 <= item["peak_open_streams"] <= item["peak_active_requests"] <= 20,
               "Invalid generation session or request limit")
        if item["status"] == "complete":
            _check(item["documents_done"] == n and
                   all(item[k] == 0 for k in ("active_requests", "open_streams", "queued_stages")),
                   "Unfinished session marked complete")
        sessions[sid] = item
    _check(any(s["status"] == "complete" for s in sessions.values()), "No complete generation session")
    return sessions


def _verify(parent, result, runner, sources, pair, config, *, synthetic=False):
    names = _inventory(parent, result)
    sessions = _sessions(parent, names, len(sources))
    frozen, rows = _restore(runner, result / "generation", sources, config, synthetic)
    _check(frozen["pair"] == pair and frozen["pair_sha256"] == runner.digest(pair),
           "Wrong prompt snapshot")
    roster = parent.json("cohort.json")
    cohort = {item["source_id"]: item for item in roster}
    _check(len(cohort) == len(roster) == len(sources) and cohort.keys() == rows.keys(),
           "Delivery roster mismatch")
    stages = (("article",) if pair["kind"] == "direct" else
              ("summary", "opening", "article") if pair.get("extra") == "serial" else
              ("summary", "article"))
    seen = {"generation/snapshot.json"} | {"generation/sessions/" + s + ".json" for s in sessions}
    states, errors, rejected, requests, first_pass = (Counter() for _ in range(5))
    by_language = {lang: defaultdict(Counter) for lang in ("ru", "en")}
    line_breaks = {lang: defaultdict(Counter) for lang in by_language}
    languages = Counter()
    max_answers = 0
    for source in sources:
        sid, lang = source["source_id"], source["lang"]
        row, item = rows[sid], cohort[sid]
        languages[lang] += 1
        for key in ("lang", "status", "reason", "prompts_version", "summary_screening",
                    "summary_meta", "article_meta"):
            _check(row.get(key) == item[key], "Restored cohort metadata mismatch: " + key)
        h, g = source["text"].encode(), row["article"].encode()
        _check(item["source_path"] == "input/" + source["path"]
               and item["article_path"] == "corpus/" + sid + ".txt"
               and item["duplicate_group"] == source["duplicate_group"]
               and item["source_sha256"] == source["sha256"] == _sha(h)
               and item["article_sha256"] == _sha(g)
               and item["source_chars"] == len(source["text"])
               and item["generated_chars"] == len(row["article"])
               and item["summary_chars"] == len(row["summary"]), "Article binding mismatch")
        for key, data in (("source_path", h), ("article_path", g)):
            path = result / item[key]
            _check(path.resolve(strict=True) == path and
                   parent.bytes(item[key]) == data == path.read_bytes(), "Local or archived text changed")

        counts = by_language[lang]
        breaks = line_breaks[lang]
        _breaks(breaks["source"], source["text"])
        _breaks(breaks["article_normalized"], row["article"])
        pieces = []
        for stage in stages:
            requests[stage] += 1
            prefix = "generation/documents/" + _sha(sid.encode()) + "/" + stage + "/"
            seen.add(prefix + "request.json")
            directory = result / prefix
            answers = 0
            for attempt in sorted(directory.glob("attempt-*.json")):
                seen.add(prefix + attempt.name)
                record = runner.read_record(attempt)
                _check(record["session_id"] in sessions, "Attempt has no session")
                state = record["state"]
                states[state] += 1
                counts[stage][state] += 1
                if state == "failed":
                    kind = record["error"]["kind"]
                    _check(re.fullmatch("[a-zA-Z_]{1,60}", kind), "Invalid transport category")
                    errors[kind] += 1
                if state not in ("succeeded", "rejected"):
                    continue
                answers += 1
                raw = record["response"]["raw"]
                if state == "rejected":
                    rejected[record["reason"]] += 1
                    _breaks(breaks[stage + "_rejected"], raw)
                else:
                    first_pass[stage] += int(answers == 1)
                    _breaks(breaks[stage + "_accepted"], raw)
                    if stage in ("opening", "article"):
                        pieces.append(raw)
            max_answers = max(max_answers, answers)
        _check(len(pieces) == (2 if "opening" in stages else 1)
               and " ".join(" ".join(part.split()) for part in pieces) == row["article"],
               "Accepted writer response differs from corpus")
        _breaks(breaks["article_raw_combined"], " ".join(pieces))

    _check(seen == names and states["succeeded"] == sum(requests.values()) and max_answers <= 6,
           "Unaccounted generation records")
    return dict(schema=1, run_id=parent.run_id, archive_sha256=parent.lineage["archive_sha256"],
                documents=len(sources), languages=languages, requests=requests,
                attempts=sum(states.values()), states=states, first_answer_accepted=first_pass,
                max_answers_per_request=max_answers, rejections=rejected, transport_errors=errors,
                by_language=by_language, line_breaks=line_breaks,
                sessions=Counter(s["status"] for s in sessions.values()),
                peak_open_streams=max(s["peak_open_streams"] for s in sessions.values()),
                peak_active_requests=max(s["peak_active_requests"] for s in sessions.values()))


def _publish(target, report):
    """Publish once. Never replace a previous audit on a rerun."""
    data = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_bytes(data)
        try:
            if os.name == "nt":
                os.rename(tmp, target)  # Atomic, fails if the destination already exists.
            else:
                os.link(tmp, target)
        except FileExistsError:
            _check(not target.is_symlink() and target.read_bytes() == data, "Earlier delivery audit differs")
    finally:
        tmp.unlink(missing_ok=True)


def audit(root, name):
    _check(re.fullmatch(r"replay16-[a-z][a-z0-9]{1,6}-80-v1", name), "Unexpected run ID")
    root = root.resolve(strict=True)
    checkout = root / "code" / name
    _check(checkout.resolve(strict=True) == checkout == Path.cwd().resolve(), "Run in private checkout")
    sys.path.insert(0, str(checkout))
    from generation import runner
    from pipeline.io import filehash, read
    from pipeline.iteration import implementation, sources_from
    from pipeline.segment_source import open_parent
    from research_protocol import replay_input
    _check(Path(runner.__file__).resolve() == checkout / "generation/runner.py",
           "Wrong generation implementation")
    replay_input.verify(root)
    manifest, sources = sources_from(root / "datasets" / replay_input.PANEL)
    _check(len(sources) == 80 and Counter(s["lang"] for s in sources) == {"ru": 40, "en": 40},
           "Expected 40 RU and 40 EN")
    pair = read(checkout / "prompts/pair.json")
    key = name.split("-")[1]
    # The catalog belongs to the source checkout. Its legacy validation would
    # run against a different, materialized generation protocol here.
    code = read(root / "checks" / (name + "-code.json"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    lab = root / "lab"
    result = lab / "runs" / name / "result"
    with open_parent(lab / "exports" / (name + ".zip")) as parent:
        conditions = parent.conditions
        _check(code["run_id"] == parent.run_id == pair["id"] == name and code["arm"] == pair["key"] == key
               and code["git_head"] == conditions["git_head"] == revision
               and code["pair"] == filehash(checkout / "prompts/pair.json")
               and code["profile"] == filehash(checkout / "profiles/final.json")
               and pair == parent.json("implementation/prompts/pair.json")
               and conditions["synthetic"] is False and conditions["implementation"] == implementation()
               and parent.json("input/manifest.json") == manifest
               and conditions["dataset_manifest_sha256"] == runner.digest(manifest),
               "Checkout, source roster or conditions drift")
        config = runner.settings({})
        _check(config == conditions["settings"]["generation"] and config["concurrency"] == 20,
               "Generation settings drift")
        with patch.dict(os.environ, SCIDAT_PARENT_WORKSPACE=str(lab)):
            report = _verify(parent, result, runner, sources, pair, config)
    _publish(root / "checks" / (name + "-delivery.json"), report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    os.umask(0o077)
    result = audit(args.root, args.name)
    print("verified", args.name, result["documents"], "documents", result["attempts"], "attempts")
