"""Independently verify both original prompt conventions and every crossed assignment."""
import argparse
from collections import Counter
import os
from pathlib import Path

from generation.protocol import source_inventory
from generation.records import digest, read_record
from generation.verify_v2 import PAIR_SHA256
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from .panel import PARENT
from .prospective import outcome, screen
from .replication import seal, ensure
from .replenishment import AUDIT as REFRESH_AUDIT, verify_design
from .stage_design import DESIGN, PLAIN, PANEL, MODULE, proposal, valid_writer
from .writer_trial import history, expected_form
from .writing import stage_info

ID = "crossed-stages-55-v1"


def expected(cfg, block, src, note=None):
    """Build the original legacy payload independently of the experimental renderer."""
    if "text" not in block:
        return expected_form(cfg,block,src,note)
    raw = src["text"]
    if note is None:
        text = block["text"].format(language=src["lang"], text=raw, content_label="Содержание",
                                    profile_label="Профиль",
                                    content_length_target=round(len(" ".join(raw.split()))*.3))
    else:
        text = block["text"].format(language=src["lang"], text=note, source_length=len(raw))
    result = dict(model=cfg["model"],messages=[dict(role="user",content=text)],stream=True,
                  stream_options=dict(include_usage=True),reasoning_effort="low",seed=42,
                  chat_template_kwargs=dict(thinking=True))
    if note is not None:
        result["max_completion_tokens"] = 65536
    return result


def historical(root):
    snap = read_record(root/"vault"/PARENT/"result/generation/snapshot.json")
    ensure(not snap["synthetic"] and digest(snap["pair"])==snap["pair_sha256"]==PAIR_SHA256,
           "Different historical pair")
    return snap["pair"]


def check_design(root,mode,sources,cfg,pair):
    name,_,_,parent = DESIGN[mode]
    ensure(pair==proposal(mode,historical(root)) and pair["id"]=="scidat-"+name, "Unregistered messages")
    panel_meta = read(root/"checks"/(PANEL+".json"))
    original = read(root/"code"/PLAIN/"prompts/pair.json")
    base_plan = read(root/"checks"/(PLAIN+"-preflight.json"))
    selection = verify_design(root,"refresh-base",sources,cfg,original,panel_meta)
    ensure(all(base_plan[k]==v for k,v in selection.items()) and base_plan["pair"]==digest(original)
           and base_plan["panel_sha256"]==panel_meta["manifest_sha256"]
           and len(sources)==base_plan["checked_inputs"]==240
           and all(base_plan[k] for k in ("replay","corrupt_rejected")), "Different baseline reservation")
    pins, invitations = dict(baseline=digest(base_plan)), {}
    if parent:
        previous = root/"lab/runs"/parent/"result"
        snap = read_record(previous/"generation/snapshot.json")
        receipt = read(root/"assessment"/(REFRESH_AUDIT if parent==PLAIN else ID)/parent/"final.json")
        with open_parent(root/"lab/exports"/(parent+".zip")) as package:
            ensure(package.run_id==parent and package.lineage==receipt["archive"] and receipt["archived"]
                   and not package.conditions["synthetic"] and not snap["synthetic"]
                   and all(package.files[k]["sha256"]==filehash(previous/k) for k in
                           ("generation/snapshot.json","input/manifest.json","cohort.json")),
                   "Parent release changed")
            for k,entry in package.files.items():
                if k.startswith("generation/documents/") and "/summary/" in k:
                    ensure(entry["sha256"]==filehash(previous/k), "First-stage history changed")
        ensure(snap["config"]==cfg and valid_writer(pair,snap["pair"]) and snap["sources"]==source_inventory(sources)
               and receipt["cohort"]==filehash(previous/"cohort.json") and receipt["snapshot"]==digest(snap)
               and filehash(previous/"input/manifest.json")==panel_meta["manifest_sha256"],"Parent drift")
        pins.update(parent=parent,receipt=digest(receipt))
        for src in sources:
            sid = src["source_id"]
            first,note = stage_info(previous,sid,"summary")
            ensure(first["payload"]==expected(cfg,pair["summary"],src), "Mismatched first-stage prompt")
            why = outcome("summary",note) or screen(src["text"],note["normalized"])["reason"]
            prior = stage_info(previous,sid,"article")
            if why:
                ensure(prior is None,"Parent writer despite rejection")
                invitations[sid] = None
                continue
            new = expected(cfg,pair["article"],src,note["normalized"])
            old = expected(cfg,snap["pair"]["article"],src,note["normalized"])
            ensure(prior and prior[0]["payload"]==old and old!=new
                   and dict(new,messages=old["messages"])==old, "Writer or settings mismatch")
            invitations[sid] = digest(new)
    return dict(**selection,control_files=pins,invitations=invitations)


def preflight(root,mode,sources,cfg,pair):
    from generation.protocol import request
    check = check_design(root,mode,sources,cfg,pair)
    parent = DESIGN[mode][3]
    for src in sources:
        sid = src["source_id"]
        ensure(request(cfg,pair["summary"],"summary",src)==expected(cfg,pair["summary"],src),
               "Wrong first request")
        note = "UNSEEN_TEST_MATERIAL_FROM_STAGE_1"
        if parent and check["invitations"][sid] is not None:
            note = stage_info(root/"lab/runs"/parent/"result",sid,"summary")[1]["normalized"]
        payload = request(cfg,pair["article"],"article",src,note)
        ensure(payload==expected(cfg,pair["article"],src,note)
               and (check["invitations"].get(sid) or digest(payload))==digest(payload),
               "Incorrect writer request")
    return check


def prior_bytes(base,previous,parent):
    earlier = base/"provenance"/parent
    ensure(filehash(earlier/"generation/snapshot.json")==filehash(previous/"generation/snapshot.json"),
           "Parent snapshot changed")
    old = {str(f.relative_to(previous)):filehash(f)
           for f in (previous/"generation/documents").glob("*/summary/*.json")}
    copied = {str(f.relative_to(earlier)):filehash(f)
              for f in (earlier/"generation/documents").glob("*/*/*.json")}
    ensure(old==copied and not list((base/"generation/documents").glob("*/summary/attempt-*.json")),
           "First stage regenerated or extra records inherited")


def audit(root, mode, archived):
    name, _, _, prior = DESIGN[mode]
    base = root/"lab/runs"/name/"result"
    plan = read(root/"checks"/(name+"-preflight.json"))
    _, sources = sources_from(base/"input")
    snap = read_record(base/"generation/snapshot.json")
    cfg, pair = snap["config"], snap["pair"]
    panel_meta = read(root/"checks"/(PANEL+".json"))
    design = check_design(root,mode,sources,cfg,pair)
    if prior:
        previous = root/"lab/runs"/prior/"result"
        prior_bytes(base,previous,prior)
    ensure(all(plan[k] == v for k,v in design.items()) and snap["synthetic"] is False
           and plan["mode"]==mode and plan["checked_inputs"]==240
           and plan["pair"] == snap["pair_sha256"] == digest(pair)
           and plan["panel_sha256"] == filehash(base/"input/manifest.json") == panel_meta["manifest_sha256"]
           and read(base/"conditions.json")["settings"]["generation"] == cfg
           and snap["sources"] == source_inventory(sources), "Unverified launch")
    roster = read(base/"cohort.json")
    rows = {r["source_id"]:r for r in roster}
    ensure(len(roster) == len(sources) == len(rows) and set(rows) == set(design["assigned_order"]),
           "Cohort loss")
    docs = base/"generation/documents"
    ensure({p.name for p in docs.iterdir()} == {hexdigest(i.encode()) for i in rows}, "Unknown job")
    result = dict(name=name, archived=archived, plan=digest(plan), snapshot=digest(snap),
                  cohort=filehash(base/"cohort.json"), documents={}, code=filehash(Path(__file__)))
    result["policy"] = {k:filehash(MODULE/k) for k in ("stage_design.py","stage_render.py",
                                                      "replenishment.py","prospective.py")}
    result["attempt_verifier"] = filehash(MODULE/"writer_trial.py")
    counts = Counter()
    for source in sources:
        sid = source["source_id"]
        row = rows[sid]
        ensure(row["source_sha256"] == source["sha256"] and row["lang"] == source["lang"]
               and row["duplicate_group"]==source["duplicate_group"]
               and row["prompts_version"] == pair["id"], "Document mismatch")
        attempts = {}
        note = None
        for stage in ("summary","article"):
            req, trials = history(base, snap, sid, stage)
            ensure(req["payload"]==expected(cfg,pair[stage],source,note),"Unexpected request")
            if prior and stage=="summary":
                first,ans = stage_info(previous,sid,stage)
                ensure(not trials and stage_info(base,sid,stage)==(first,ans) and
                       first["payload"]==req["payload"], "Not an inherited brief")
                counts["summary.inherited"] += 1
            else:
                ensure(trials and all(t["error"]["retryable"] for t in trials[:-1]),
                       "Missing response or wrong retry")
                ans = trials[-1]["response"]
            if prior and stage=="article":
                ensure(digest(req["payload"])==design["invitations"][sid], "Writer payload drift")
            text = ans["normalized"]
            ensure(text == " ".join(ans["raw"].split()) and ans["meta"] == row[stage+"_meta"],
                   "Response identity")
            reason = outcome(stage, ans)
            attempts[stage] = dict(n=len(trials), payload=digest(req["payload"]), history=digest(trials),
                                   finish=ans["meta"]["finish_reason"])
            counts.update(stage+"."+t["state"] for t in trials)
            if stage == "summary":
                note = text
                check = None if reason else screen(source["text"], text)
                ensure(row["summary_chars"] == len(text) and row["summary_screening"] == check,
                       "Screen disagrees")
                reason = reason or check["reason"]
                if reason:
                    ensure(not prior or design["invitations"][sid] is None,"Lost eligible brief")
                    ensure(not (docs/hexdigest(sid.encode())/"article").exists()
                           and row["generated_chars"] == 0, "Ineligible writer")
                    break
            else:
                ensure(row["generated_chars"] == len(text), "Wrong response length")
        ensure(row["reason"] == reason and row["status"] == ("excluded" if reason else "ok"),
               "Admission does not follow from response")
        if reason:
            ensure(row["article_path"] is None and row["article_sha256"] is None, "Excluded article")
        else:
            body = base.joinpath(*safe_parts(row["article_path"])).read_bytes()
            ensure(body == text.encode() and hexdigest(body) == row["article_sha256"], "Article drift")
        result["documents"][sid] = dict(reason=reason, stages=attempts, note=digest(note), article=row["article_sha256"])
    result["attempts"] = dict(counts)
    ensure(counts["article.started"] == 0, "Unexpected interrupted count")
    if archived:
        with open_parent(root/"lab/exports"/(name+".zip")) as parent:
            ensure(parent.run_id == name and not parent.conditions["synthetic"], "Wrong archive")
            for path in ("input/manifest.json","cohort.json","conditions.json","generation/snapshot.json"):
                ensure(parent.files[path]["sha256"] == filehash(base/path), "Archive mismatch")
            result["archive"] = parent.lineage
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=tuple(DESIGN))
    parser.add_argument("--archives", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    target = root/"assessment"/ID/DESIGN[args.mode][0]
    with lock(target/".lock"):
        data = audit(root, args.mode, args.archives)
        if args.archives and (target/"preliminary.json").exists():
            prelim = dict(data,archived=False)
            del prelim["archive"]
            ensure(prelim==read(target/"preliminary.json"), "Preliminary cohort changed")
        seal(target/("final.json" if args.archives else "preliminary.json"), data)
        print(data["name"], data["attempts"], dict(Counter(x["reason"] for x in data["documents"].values())),
              "archived", data["archived"])
