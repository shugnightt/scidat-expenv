"""Verify the writer-system contrast for every assigned source, including exclusions."""
import argparse
import os
from collections import Counter
from pathlib import Path

from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.segment_source import open_parent
from .materialize import SPECIALIST, ARMS
from .panel import ensure
from .replication import PILOT, seal
from .writing import stage_info

MODULE = Path(__file__).parent
ORIGINAL = "iter034-commission60-v1"


def valid_writer(current, origin):
    """Allow a V34 or V39 summary producer. Only V34 lacks the delivery suffix."""
    writer = current["parent_writer"]
    if writer not in SPECIALIST.values() or current["summary"] != origin["summary"]:
        return False
    delivery = read(MODULE/"delivery.json")
    systems = read(MODULE/"specialist.json")
    source = read(MODULE/"commission.json")
    expected = source["summary"] if writer == PILOT else read(MODULE/"evidence.json")
    if current["delivery"] != delivery or expected != current["summary"]:
        return False
    for lang in ("ru", "en"):
        form = source["article"][lang]
        plain = dict(form, text=form["text"]+"\n\n"+delivery[lang])
        if origin["article"][lang] != (form if writer == PILOT else plain):
            return False
        if current["article"][lang] != dict(plain, system=systems[lang]):
            return False
    return True


def expected_form(cfg, template, source, summary=None):
    """Reconstruct the exact payload without calling the production renderer."""
    form = template[source["lang"]]
    material = source["text"] if summary is None else summary
    body = form["text"].format(text=material, words=len(source["text"].split()))
    req = dict(model=cfg["model"], stream=True, stream_options={"include_usage": True},
               reasoning_effort="low", seed=42, chat_template_kwargs={"thinking": True},
               messages=[dict(role="system", content=form["system"]), dict(role="user", content=body)])
    if summary is not None:
        req["max_completion_tokens"] = 65536
    return req


def writer_change(old, new, lang):
    ensure(len(old["messages"]) == 2, "Wrong parent writer message count")
    msg = dict(role="system", content=read(MODULE/"specialist.json")[lang])
    ensure(old["messages"][0] != msg and dict(old, messages=[msg, old["messages"][1]]) == new,
           "Other change in the writer request")


def parent_files(root, name, panel, archived):
    base = root/"lab/runs"/name/"result"
    files = ("generation/snapshot.json", "input/manifest.json", "cohort.json", "conditions.json")
    stamps = {k:filehash(base/k) for k in files}
    ensure(stamps["input/manifest.json"] == panel, "Source panel changed")
    snap = read_record(base/files[0])
    ensure(not snap["synthetic"] and snap["config"] == read(base/files[3])["settings"]["generation"],
           "Not a live generation")
    if archived:
        with open_parent(root/"lab/exports"/(name+".zip")) as parent:
            ensure(parent.run_id == name and not parent.conditions["synthetic"] and
                   all(parent.files[k]["sha256"] == v for k,v in stamps.items()), "Archive mismatch")
            stamps["archive"] = parent.lineage
    rows = read(base/files[2])
    ensure(len(rows) == len({r["source_id"] for r in rows}) == 60, "Development roster required")
    return base, snap, {r["source_id"]:r for r in rows}, stamps


def verify_parent(root, mode, sources, pair, cfg, panel):
    from generation.protocol import request
    ref = SPECIALIST[mode]
    base, old, rows, stamps = parent_files(root, ref, panel, True)
    origin = ORIGINAL if ref == PILOT else ref
    snap = read_record(root/"lab/runs"/origin/"result/generation/snapshot.json")
    ensure(cfg == old["config"] and pair["parent_writer"] == ref and valid_writer(pair, snap["pair"]),
           "Wrong study variant")
    ensure(len(sources) == 60 and set(rows) == {s["source_id"] for s in sources}, "Roster changed")
    available = {}
    for source in sources:
        sid = source["source_id"]
        row = rows[sid]
        ensure(hexdigest(source["text"].encode()) == row["source_sha256"] and row["lang"] == source["lang"],
               "Wrong source")
        first, note = stage_info(base, sid, "summary")
        expected = expected_form(cfg, pair["summary"], source)
        ensure(first["payload"] == expected == request(cfg, pair["summary"], "summary", source)
               and note["meta"]["finish_reason"] == "stop", "Summary must be reused unchanged")
        if row["status"] != "ok":
            ensure(row["status"] == "excluded" and row["summary_screening"]["reason"] == row["reason"]
                   and stage_info(base, sid, "article") is None, "Unexpected missing writer")
            continue
        old_req, answer = stage_info(base, sid, "article")
        current = request(cfg, pair["article"], "article", source, note["normalized"])
        writer_change(old_req["payload"], current, source["lang"])
        ensure(current == expected_form(cfg, pair["article"], source, note["normalized"])
               and hexdigest(answer["normalized"].encode()) == row["article_sha256"], "Writer mismatch")
        available[sid] = digest(current)
    ensure(len(available) == (60 if ref == PILOT else 59), "Unplanned coverage")
    return dict(control=ref, control_files=stamps, invitations=available, reused=60)


def history(base, snap, sid, stage, *, interruption=None):
    folder = base/"generation/documents"/hexdigest(sid.encode())/stage
    item = read_record(folder/"request.json")
    key = digest(dict(snapshot_sha256=digest(snap), source_id=sid, stage=stage,
                      request_sha256=digest(item["payload"])))
    ensure(item == dict(stage_sha256=key, source_id=sid, stage=stage, payload=item["payload"]),
           "Stage signature")
    files = sorted(folder.glob("attempt-*.json"))
    trials = [read_record(f) for f in files]
    for i, t in enumerate(trials, 1):
        state = "succeeded" if i == len(trials) else "failed"
        if stage == "article" and i == 1 and len(trials) == 2 and t == interruption:
            state = "started"
        ensure(t["stage_sha256"] == key and t["attempt"] == i and
               files[i-1].name == f"attempt-{i:06d}.json" and t["state"] == state, "Attempt chain")
    return item, trials


def audit(root, mode, final):
    name, ref = ARMS[mode], SPECIALIST[mode]
    trial = read(root/"checks"/(name+"-preflight.json"))
    panel = trial["panel_sha256"]
    old, control, rows, stamps = parent_files(root, ref, panel, True)
    new, current, results, verified = parent_files(root, name, panel, final)
    ensure(stamps == trial["control_files"] and set(rows) == set(results) and
           trial["pair"] == digest(current["pair"]) and control["config"] == current["config"] and
           control["sources"] == current["sources"], "Preflight drift")
    attempts, excluded, response = Counter(), {}, {}
    for sid, row in rows.items():
        now = results[sid]
        ensure(all(row[k] == now[k] for k in ("lang", "source_sha256", "summary_meta", "summary_screening")),
               "Source, summary or screening changed")
        text = new.joinpath(*safe_parts(now["source_path"])).read_bytes()
        ensure(hexdigest(text) == row["source_sha256"], "Source body")
        src = dict(lang=row["lang"], text=text.decode())
        item, trials = history(new, current, sid, "summary")
        before, note = stage_info(old, sid, "summary")
        ensure(not trials and stage_info(new, sid, "summary") == (before,note)
               and item["payload"] == before["payload"] == expected_form(current["config"],
               current["pair"]["summary"], src), "Unplanned summary request or changed inherited response")
        if now["status"] != "ok":
            ensure(now["status"] == "excluded" and now["reason"], "Unexplained exclusion")
            excluded[sid] = now["reason"]
        if sid not in trial["invitations"]:
            ensure(not (new/"generation/documents"/hexdigest(sid.encode())/"article").exists()
                   and now["reason"] == row["reason"], "Writer was not eligible")
            continue
        sent, trials = history(new, current, sid, "article")
        writer_change(stage_info(old, sid, "article")[0]["payload"], sent["payload"], row["lang"])
        ensure(trials and sent["payload"] == expected_form(current["config"], current["pair"]["article"],
               src, note["normalized"]) and trial["invitations"][sid] == digest(sent["payload"]),
               "Wrong writer request")
        ans = trials[-1]["response"]
        ensure(ans["normalized"] == " ".join(ans["raw"].split()) and now["article_meta"] == ans["meta"],
               "Answer drift")
        if now["status"] == "ok":
            data = new.joinpath(*safe_parts(now["article_path"])).read_bytes()
            ensure(ans["meta"]["finish_reason"] == "stop" and data == ans["normalized"].encode()
                   and hexdigest(data) == now["article_sha256"], "Invalid article")
        attempts.update(t["state"] for t in trials)
        response[sid] = dict(digest=digest(ans), finish=ans["meta"]["finish_reason"], attempts=len(trials))
    return dict(name=name, control=ref, files=verified, base=stamps, excluded=excluded, replies=response,
                attempts=dict(attempts), code=filehash(Path(__file__)), final=final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=tuple(SPECIALIST))
    parser.add_argument("--archives", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    target = root/"assessment/writer-trial-v1"/args.mode
    with lock(target/".lock"):
        result = audit(root, args.mode, args.archives)
        seal(target/("final.json" if args.archives else "preliminary.json"), result)
        print(result["name"], result["attempts"], result["excluded"], "final", result["final"])
