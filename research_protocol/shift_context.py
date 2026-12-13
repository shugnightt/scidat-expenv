"""Read all completed E5 records before the separate topology job finishes."""
import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np
from measurement.bootstrap import BOOTSTRAP_SEED, REPEATS, draws_for
from measurement.statistics import delta_shift, index_shuffle
from pipeline.analysis import balance
from pipeline.io import filehash, hexdigest, lock, read

from .assessment import ensure
from .priority_whole import IDS, PANEL, PREFIX, freeze, retrieve
from .uncertainty import bands, load

STUDY = "paired-shifts-measured-260-v1"


def membership(docs, roles, rows):
    """Apply the production rules in their usual order. Never fill an undefined value."""
    members = []
    for i, d in docs.items():
        s = roles[i]
        m = dict(source_id=i, lang=s["lang"], role=s["role"], quintile=s["quintile"],
                 status=d["status"], reason=d["reason"], rank_sha256=hexdigest(
                     ("scidat.balance.v1:42:" + i).encode()))
        if m["status"] == "ok":
            r = rows[i, "generated"]
            if r["status"] == "invalid":
                m.update(status="excluded", reason=r["reasons"][0])
        members.append(m)
    balance(members)
    return {m["source_id"]: m for m in members}


def prepare(root):
    base = root / PREFIX
    frozen = read(base / "inputs.json")
    ensure(frozen["panel"] == PANEL, "Panel changed")
    path = root / "private/v38-internal-pairs-v1/membership.json"
    # All rows in the parent cohort, even ones flagged for later release review.
    roster = [r for r in read(path)["roster"] if r["run"] == IDS[1]]
    planned = {r["source_id"]: r for r in roster}
    ensure(len(planned) == len(roster) == 258, "Unbalanced study roster")
    check = root / "checks/study260-replication-v1.json"
    registry = read(check)["roles"]
    ensure(Counter(r["arm"] for r in registry.values()) == {"replication": 260, "development": 60},
           "Unknown registration")
    roles = {i: r for i, r in registry.items() if r["arm"] == "replication"}
    all_rows = {}
    refs = {}
    for j, name in enumerate(IDS):
        run = root / "lab/runs" / name / "result"
        hashes = frozen["runs"][name]
        ensure(all(filehash(run / p) == h for p, h in hashes.items()), "Changed run")
        docs = {r["source_id"]: r for r in read(run / "cohort.json")}
        ensure(set(docs) == set(roles) and len(roles) == 260, "Parent roster")
        ok = {i for i in docs if docs[i]["status"] == "ok"}
        ensure(set(roles) - ok == ({"11721"} if j else set()), "Unexpected loss")
        if j:
            ensure(ok - set(planned) == {"91836"} and set(planned) < ok, "Balance loss")
        rows, refs[name] = retrieve(base / name / "shifts")
        expected = ("generated",) if j else ("human", "generated")
        ensure(set(rows) == {(i, o) for i in ok for o in expected}, "Incomplete E5")
        for (i, o), r in rows.items():
            doc = docs[i]
            ensure(r["lang"] == roles[i]["lang"] == doc["lang"], "Changed language")
            ensure(doc["source_sha256"] == roles[i]["sha256"], "Source identity")
            ensure(r["text_sha256"] == doc["source_sha256" if o == "human" else "article_sha256"],
                   "Text identity")
            if i in planned:
                ensure(planned[i]["human"] == doc["source_sha256"] and
                       planned[i]["lang"] == roles[i]["lang"] and
                       planned[i]["quintile"] == roles[i]["quintile"], "Roster mismatch")
                if j:
                    ensure(planned[i]["generated"] == r["text_sha256"], "New text mismatch")
            if r["status"] == "invalid":
                # This known measurement failure requires exclusion of the whole pair.
                # A different failure must stop the report for separate investigation.
                ensure(j and o == "generated" and r["perturbation"] is None and
                       r["reasons"] == ["perturbation:no_eligible_dictionary_positions"] and
                       r["shuffle"] is not None and 0 <= r["shuffle"] <= 2, "Unreviewed invalid record")
            else:
                ensure(r["status"] == "ok" and not r["reasons"] and
                       all(r[k] is not None and 0 <= r[k] <= 2 for k in ("perturbation", "shuffle")),
                       f"Undefined E5 record {i} {o}")
        all_rows[name] = rows
    ensure(len({v["method"] for v in refs.values()}) == 1, "Changed method")
    ensure(Counter(roles[i]["lang"] for i in planned) == {"ru": 129, "en": 129}, "Language parity")
    resolved = membership(docs, roles, all_rows[IDS[1]])
    losses = {i: m for i, m in resolved.items() if m["status"] != "ok"}
    eligible = sorted(set(resolved) - set(losses))
    # Assertions concern the observed event, never an input to balance().
    ensure(set(losses) == {"11721", "21241", "65599", "91836"} and
           losses["21241"]["reason"] == "perturbation:no_eligible_dictionary_positions" and
           all(losses[i]["reason"] == "language_balance" for i in ("65599", "91836")) and
           set(eligible) < set(planned), "Unreviewed composition")
    ensure(Counter(roles[i]["lang"] for i in eligible) == {"ru": 128, "en": 128},
           "Measured balance")
    ensure(all(not r["flags"] or i in eligible for i, r in planned.items()), "Review flags affected score")
    provenance = dict(losses=losses, membership=filehash(path), roles=filehash(check),
                      inputs=filehash(base / "inputs.json"),
                      receipts=refs, records=sum(r["n"] for r in refs.values()))
    return all_rows, roles, eligible, provenance


def analyze(rows, roles, group, scope):
    ids = [i for i in group if scope == "ALL" or roles[i]["lang"].upper() == scope]
    w = draws_for([roles[i] for i in ids], REPEATS, BOOTSTRAP_SEED)
    estimates = {}
    deltas = []
    human = [rows[IDS[0]][i, "human"] for i in ids]
    for name in IDS:
        generated = [rows[name][i, "generated"] for i in ids]
        h, g = (np.array([r["perturbation"] for r in seq], dtype=np.float64) for seq in (human, generated))
        means = [float(v.mean()) for v in (h, g)]
        point = delta_shift(*means)[0]
        ensure(point is not None, "Missing signed shift")
        index = index_shuffle(human + generated, seed=42, epsilon=1e-10)
        ensure(index["n_h"] == len(ids) and index["value"] is not None, "Index loss")
        u, v = w @ h / len(h), w @ g / len(g)
        ensure(np.all(u > 0) and np.all(v > 0), "Nonpositive resample")
        d = np.abs(np.log(u) - np.log(v))
        estimates[name] = dict(delta=point, abs_delta=abs(point), kl_shuffle=index["value"],
                               means=means, abs_delta_band=bands(d))
        deltas.append(d)
    change = deltas[0] - deltas[1]
    result = dict(parents=ids, estimates=estimates, abs_delta_decrease=bands(change),
                  improved=int((change > 0).sum()), seed=BOOTSTRAP_SEED)
    print(scope, len(ids), [[round(x[k], 7) for k in ("delta", "kl_shuffle")] for x in estimates.values()],
          result["improved"], [round(x, 6) for x in bands(change)["q"]], flush=True)
    return result


def compare(root, report):
    checked = {}
    for name in IDS:
        rows, src = load(root / "assessment" / name / "whole")
        official = {r["source_id"] for r in rows}
        expected = set(report["scopes"]["ALL"]["parents"])
        ensure((name == IDS[0] and len(official) == 260 and expected < official) or
               (name == IDS[1] and expected == official), "Official roster differs")
        for scope, item in report["scopes"].items():
            subset = set(item["parents"])
            group = [r for r in rows if r["source_id"] in subset]
            ensure(len(group) == 2 * len(subset), "Paired size")
            from .assessment import statistics
            stats = statistics(group)
            for k in ("delta", "kl_shuffle"):
                ensure(abs(stats[k] - item["estimates"][name][k]) < 1e-12, "Invalidated " + name + " " + k)
        checked[name] = src["observations_sha256"]
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("preview", "combined", "official"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    dest = root / STUDY
    with lock(dest / (args.stage + ".lock")):
        rows, roles, ids, provenance = prepare(root)
        report = dict(preliminary=True, sources=provenance, program=filehash(Path(__file__)),
                      scopes={lang: analyze(rows, roles, ids, lang) for lang in ("ALL", "RU", "EN")})
        unbalanced = sorted(ids + [i for i, m in provenance["losses"].items()
                                   if m["reason"] == "language_balance"])
        report["before_balance_only"] = analyze(rows, roles, unbalanced, "ALL")
        path = dest / "preview.json"
        if args.stage == "preview":
            freeze(path, report)
        else:
            ensure(read(path) == report, "Changed preview")
            offline = compare(root / PREFIX if args.stage == "combined" else root, report)
            freeze(dest / (args.stage + ".json"), dict(verified=offline, preview=filehash(path)))
        print("checked", args.stage, provenance["records"], flush=True)


if __name__ == "__main__":
    main()
