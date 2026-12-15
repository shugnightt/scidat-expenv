"""Blinded two-order appraisals of the specialist writers on the development panel."""
import argparse
from collections import Counter
import os
from pathlib import Path

from generation.protocol import settings
from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from .cross_order import ID as PREVIOUS, contrast
from .materialize import ARMS, SPECIALIST
from .order_review import collect
from .purpose_outcomes import decision, CHECKS, overview
from .purpose_reader import history, request, SCHEMA, PARALLEL, plan_order
from .replication import seal, ensure
from .vote_sensitivity import verdict
from .writer_trial import parent_files

ID = "writer-review-40-41-v1"


def prepare(root, target):
    cfg = settings({})
    template = read(SCHEMA)
    past = root/"reviews"/PREVIOUS
    plan = read(past/"design.json")
    prior = read(past/"final.json")
    vote_file = root/"reviews/vote-sensitivity-v1/assessment.json"
    votes = read(vote_file)
    reader = plan["reader"]
    ensure(plan["study"] == PREVIOUS and plan["template"] == filehash(SCHEMA)
           and cfg["concurrency"] == PARALLEL == 20 and plan["deadline"] == 7200
           and reader["model"] == cfg["model"] and reader["seed"] == cfg["seed"] == 42
           and prior["design"] == filehash(past/"design.json") and prior["final"]
           and votes["parent"] == filehash(past/"final.json"), "Prior reader evidence changed")
    old = prior["observations"]
    ensure(set(old) == set(votes["votes"]) == set(SPECIALIST.values()), "Missing control")
    assigned = plan["assigned"]
    items, inputs, audits = {}, {}, {}
    for mode, control in SPECIALIST.items():
        name = ARMS[mode]
        certificate = root/"assessment/writer-trial-v1"/mode/"final.json"
        audit = read(certificate)
        first = read(root/"checks"/(name+"-preflight.json"))
        base, _, rows, stamps = parent_files(root, name, first["panel_sha256"], True)
        ensure(audit["final"] and audit["name"] == name and audit["control"] == control
               and audit["files"] == stamps, "Writer audit required")
        audits[name] = filehash(certificate)
        docs = read(base/"input/manifest.json")["documents"]
        flips, _ = plan_order(docs, "development")
        ensure({d["source_id"]:{k:d[k] for k in ("lang", "quintile","sha256")} for d in docs} == assigned
               and set(rows) == set(assigned), "Different roster")
        for sid, row in rows.items():
            doc = assigned[sid]
            ensure(row["lang"] == doc["lang"] and row["source_sha256"] == doc["sha256"],
                   "Different source")
            if row["status"] != "ok":
                ensure(row["status"] == "excluded" and row["reason"] == audit["excluded"][sid],
                       "Unexplained exclusion")
                continue
            pair = tuple(base.joinpath(*safe_parts(row[k+"_path"])).read_bytes().decode()
                         for k in ("source", "article"))
            ensure([hexdigest(t.encode()) for t in pair] == [doc["sha256"], row["article_sha256"]]
                   and row["article_meta"]["finish_reason"] == "stop", "Pair changed")
            for reverse in (False, True):
                key = digest([ID,name,sid,reverse])
                flip = (sid in flips) != reverse
                orig = old[control][int(reverse)].get(sid)
                if orig:
                    ensure(orig["flip"] == flip and orig["lang"] == doc["lang"], "Control order")
                meta = dict(run=name, sid=sid, lang=doc["lang"], flip=flip, repeat=reverse,
                            h=doc["sha256"], g=row["article_sha256"])
                ordered = pair[::-1] if flip else pair
                ensure(key not in items, "Duplicate assessment")
                items[key] = (meta, ordered)
                inputs[key] = request(reader, template, doc["lang"], ordered)
    ensure(len(items) == 238 and len(assigned) == 60, "Unexpected number of texts")
    info = dict(id=ID, reader=reader, template=filehash(SCHEMA), concurrency=PARALLEL,
                deadline=7200, prior=votes["parent"], votes=filehash(vote_file), assigned=assigned,
                audits=audits, items={k:m for k,(m,_) in items.items()}, provider_profile=digest(cfg),
                signatures={k:digest(x) for k,x in inputs.items()}, code=filehash(Path(__file__)))
    seal(target/"design.json", info)
    print("verified", len(items), "new readings, prior observations reused", flush=True)
    return cfg, info, inputs, items, old, votes["votes"]


def with_vote(row, record, schema):
    """Do not fill any missing quotations. A categorical answer is an extra indicator."""
    ensure(record["key"] == row["key"] and record["request"] == row["signature"], "Answer identity")
    if record["state"] != "received" or record["response"]["meta"]["finish_reason"] != "stop":
        return row
    more = verdict(record["response"]["raw"], schema, row["flip"])
    if row.get("parsed"):
        ensure(more and all(more[k] == row[k] for k in ("same","together","gap_g","gap_h","gap_unclear")),
               "Invalid vote mapping")
    return dict(row, **(more or {}))


def paired(ids, controls, votes, trial):
    out = {k:contrast(ids, controls, trial, k) for k in CHECKS}
    out["vote"] = contrast(ids, votes, trial, "vote")
    return out


def evaluate(target, info, items, controls, votes):
    template = read(SCHEMA)
    new = {ARMS[m]:[{},{}] for m in SPECIALIST}
    states = Counter()
    for key, (meta, pair) in items.items():
        folder = target/"answers"/key
        obs = decision(folder, key, meta, info["reader"], template, pair)
        ensure(info["signatures"][key] == obs["signature"], "Reader payload")
        record = history(folder, obs["signature"])[-1]
        entry = with_vote(obs, record, template["schema"])
        new[meta["run"]][int(meta["repeat"])][meta["sid"]] = entry
        states[entry.get("error", "parsed")] += 1
    result = dict(design=filehash(target/"design.json"), observations=new, states=dict(states), scopes={})
    print("all", dict(states))
    for scope in ("all","ru","en"):
        ids = sorted(i for i, d in info["assigned"].items() if scope=="all" or d["lang"]==scope)
        scope_result = result["scopes"][scope] = {}
        for mode, ref in SPECIALIST.items():
            trial = new[ARMS[mode]]
            comparison = paired(ids, controls[ref], votes[ref], trial)
            scope_result[mode] = dict(arms=[overview(ids, *g) for g in (controls[ref], trial)],
                                      comparisons=comparison)
            for k, item in comparison.items():
                print(scope, mode, k, item["n"], *(item["scores"][j]["counts"]
                      for j in ("same","together","gap_g")), flush=True)
    seal(target/"final.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("verify","read","report"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    target = root/"reviews"/ID
    with lock(target/".lock"):
        cfg, info, inputs, items, controls, votes = prepare(root, target)
        if args.phase == "read":
            collect(root, target, cfg, inputs)
        if args.phase != "verify":
            evaluate(target, info, items, controls, votes)


if __name__ == "__main__":
    main()
