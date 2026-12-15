"""Audit new allocations on the second development panel without changing the prior audit identity."""
import argparse
from collections import Counter
import os
from pathlib import Path

from generation.protocol import source_inventory
from generation.records import digest, read_record
from pipeline.io import canonical, filehash, hexdigest, lock, read, safe_parts
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from .fresh_input import REFRESH, ORIGINAL, partition
from .materialize import REFRESHED
from .replication import FRESH, ensure, seal
from .writer_trial import history, expected_form
from .prospective import outcome, screen

MODULE = Path(__file__).parent
AUDIT = "replenishment-52-v1"


def roles_for(sources, panel, registration):
    n = 240
    ensure(panel==REFRESH.parts[0][0], "Unknown panel")
    roles = {i:r for i,r in registration.items() if r["panel"] == panel}
    ensure(len(roles) == len(sources) == n == len({s["source_id"] for s in sources})
           and set(roles) == {s["source_id"] for s in sources}, "Roster changed")
    strata = Counter()
    for s in sources:
        sid = s["source_id"]
        role = roles[sid]
        ensure(s["duplicate_group"] == sid == role["group"] and s["is_test"] is False
               and s["sha256"] == role["h"] == hexdigest(s["text"].encode())
               and all(s[k] == role[k] for k in ("lang", "quintile")), "Identity or stratum changed")
        strata[s["lang"],s["quintile"],role["role"]] += 1
    v = 2
    ensure(strata == {(l,q,r):c for l in ("ru","en") for q in range(1,6)
                      for r,c in (("train",n//10-2*v),("internal_test",v),("validation",v))},
           "Invalid role count")
    return roles


def verify_design(root, mode, sources, cfg, pair, panel_meta):
    name, panel, form = REFRESHED[mode]
    record = read(root/"checks"/(REFRESH.name+".json"))
    original = read(root/"checks"/(ORIGINAL.name+".json"))
    intake = read(root/"datasets"/panel/"manifest.json")
    panels,prescribed = partition(intake["documents"],REFRESH)
    ensure(intake["dataset_id"]==panel and intake["selection"]["parent"]==REFRESH.name
           and panels[panel]==intake["documents"] and prescribed==record["roles"]
           and intake["selection"]["manifest_sha256"]==record["panel_sha256"]
           and not set(prescribed).intersection(original["roles"])
           and not {d["h"] for d in prescribed.values()}.intersection(d["h"] for d in original["roles"].values()),
           "Allocation changed or overlaps the initial 600")
    ensure(panel_meta == record["panels"][panel] and
           hexdigest(canonical(record["roles"])) == panel_meta["roles_sha256"], "Wrong reservation")
    roles = roles_for(sources, panel, record["roles"])
    snapshot = "generation/snapshot.json"
    previous = root/"lab/runs"/FRESH/"result"/snapshot
    with open_parent(root/"lab/exports"/(FRESH+".zip")) as parent:
        ensure(parent.run_id == FRESH and parent.files[snapshot]["sha256"] == filehash(previous),
               "Control archive changed")
    old = read_record(previous)
    ensure(not old["synthetic"] and old["config"] == cfg
           and all(pair[k] == old["pair"][k] for k in ("article","delivery","mode"))
           and pair["id"] == "scidat-" + name and pair["panel"] == panel
           and pair["first_stage"] == (form or "commission.json")
           and pair["summary"] == (read(MODULE/form) if form else old["pair"]["summary"]),
           "Unregistered treatment or generation configuration")
    ensure(not set(roles).intersection(s["source_id"] for s in old["sources"])
           and not {d["h"] for d in roles.values()}.intersection(s["source_sha256"] for s in old["sources"]),
           "Control contamination")
    return dict(control_snapshot=digest(old), fresh=len(roles), roles=digest(roles),
                assigned_order=sorted(roles, key=lambda x:digest(["refresh240-v1",x])))


def audit(root, mode, archived):
    name, panel, _ = REFRESHED[mode]
    base = root/"lab/runs"/name/"result"
    plan = read(root/"checks"/(name+"-preflight.json"))
    _, sources = sources_from(base/"input")
    snap = read_record(base/"generation/snapshot.json")
    cfg, pair = snap["config"], snap["pair"]
    panel_meta = read(root/"checks"/(panel+".json"))
    design = verify_design(root, mode, sources, cfg, pair, panel_meta)
    ensure(all(plan[k] == v for k,v in design.items()) and snap["synthetic"] is False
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
    result["policy"] = filehash(MODULE/"prospective.py")
    result["attempt_verifier"] = filehash(MODULE/"writer_trial.py")
    counts = Counter()
    for source in sources:
        sid = source["source_id"]
        row = rows[sid]
        ensure(row["source_sha256"] == source["sha256"] and row["lang"] == source["lang"]
               and row["prompts_version"] == pair["id"], "Document mismatch")
        attempts = {}
        note = None
        for stage in ("summary","article"):
            req, trials = history(base, snap, sid, stage)
            ensure(trials and all(t["error"]["retryable"] for t in trials[:-1])
                   and req["payload"] == expected_form(cfg, pair[stage], source, note), "Unexpected request")
            ans = trials[-1]["response"]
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
        result["documents"][sid] = dict(reason=reason, stages=attempts)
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
    parser.add_argument("mode", choices=tuple(REFRESHED))
    parser.add_argument("--archives", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    target = root/"assessment"/AUDIT/REFRESHED[args.mode][0]
    with lock(target/".lock"):
        data = audit(root, args.mode, args.archives)
        if args.archives and (target/"preliminary.json").exists():
            expected = dict(data,archived=False)
            del expected["archive"]
            ensure(expected==read(target/"preliminary.json"), "Preliminary cohort changed")
        seal(target/("final.json" if args.archives else "preliminary.json"), data)
        print(data["name"], data["attempts"], dict(Counter(x["reason"] for x in data["documents"].values())),
              "archived", data["archived"])
