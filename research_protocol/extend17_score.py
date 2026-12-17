"""Recombine complete articles with V57 RU without changing any parent release.

The 60-pair panel restores only the valid RU excluded for language balance.
The 59-pair control always uses the previous official RU cohort. Both panels
rebalance English once against their own RU, before any outcome comparison.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import zipfile

from generation.records import digest, read_record
from pipeline.analysis import balance
from pipeline.io import filehash, hexdigest, identifier, read, save
from .assessment import ensure
from .independent_primary import scalar
from .language_grid import KEYS, check, native, restrict
from .paired_grid import members, verify_group
from .serial_release import certified
from .uncertainty import load

GRID = "whole-language-coverage-16-v1"
GRID_SHA = "6c8b66441bad0cf9b7850b51f4537938969b0f2339afcd8ad0db3761f8e440f8"
RU = "iter057-serial120-v1"
V34B = "iter034b-commission60-v1"
NEW50 = "cross17-v02ru-v34ben-reserve-v1"
NEW50_SHA = "3e0a1064c473f31ccd7c5001fe8ebc42b93a2289f1d54d290bddef571f86d8c3"
V10 = "replay16-v10-80-v1"
P85 = "night14-p85-60-v1"
REPEATS = {
    "V37b-A+V42": ("night14-a-60-v1", 30, "iter042-plain120-v1"),
    "V37b-B+V48": ("night14-b-60-v1", 29, "iter048-author-repeat120-v1"),
}
SIDES = ("human", "generated")


def independent(data):
    estimate = native(data)
    control = scalar(data)
    check(estimate[1:], [control[k] for k in KEYS])
    return estimate


def english_protocol(snapshot):
    pair, cfg = snapshot["pair"], snapshot["config"]
    ensure(not snapshot["synthetic"] and digest(pair) == snapshot["pair_sha256"], "Snapshot mismatch")
    # Transport, prose experiment notes, response inventories and labels vary across runs.
    # Bind the actual English template blocks, model, efforts, sampling and output budgets.
    return dict(templates={s: digest(pair[s]["en"]) for s in ("summary", "article")},
                model=cfg["model"], seed=cfg["seed"], first=cfg["reasoning_effort"],
                writer=cfg.get("article_reasoning_effort", cfg["reasoning_effort"]),
                article_max=cfg["article_max_completion_tokens"],
                summary_max=cfg.get("summary_max_completion_tokens"),
                temperature=cfg.get("temperature"), top_p=cfg.get("top_p"),
                sampling=cfg.get("article_sampling", {}))


def unique(panel):
    for k in ("source_id", "duplicate_group", "sha256"):
        ensure(len({p[k] for p in panel}) == len(panel), "Overlapping sources: " + k)
    ensure(all(1 <= p["quintile"] <= 5 and p["status"] == "ok" for p in panel),
           "Invalid pair or quintile")
    return panel


def complete(base, candidates, n=60):
    """Keep the original EN arm intact and fill the least represented quintile."""
    ensure(len(base) <= n <= len(base) + len(candidates), "Insufficient or excess base")
    unique(base + candidates)
    ensure(all(p["lang"] == "en" for p in base + candidates), "Only EN can be extended")
    counts = Counter(p["quintile"] for p in base)
    pool, chosen = list(candidates), list(base)
    while len(chosen) < n:
        p = min(pool, key=lambda x: (counts[x["quintile"]], x["rank_sha256"], x["source_id"]))
        pool.remove(p)
        counts[p["quintile"]] += 1
        chosen.append(p)
    return chosen


def before_balance(docs, entries, rows, official, run):
    """Restore complete pairs only, replay the parent balance as a consistency check."""
    ensure(len(entries) == len(docs) == len({m["source_id"] for m in entries}), "Bad memberships")
    by_id = {d["source_id"]: d for d in docs}
    ensure(by_id.keys() == {m["source_id"] for m in entries}, "Member ID mismatch")
    restored = []
    for m in entries:
        sid = m["source_id"]
        if m["status"] != "ok" and m["reason"] != "language_balance":
            continue
        d = by_id[sid]
        rank = hexdigest(("scidat.balance.v1:42:" + sid).encode())
        ensure((m["status"], m["reason"]) in (("ok", ""), ("excluded", "language_balance"))
               and m["rank_sha256"] == rank and m["source_sha256"] == d["sha256"]
               and int(m["quintile"]) == d["quintile"] and d["lang"] == m["lang"],
               "Parent metadata changed")
        for side, field in zip(SIDES, ("source_sha256", "article_sha256")):
            row = rows[sid, side]
            ensure(row["source_id"] == row["pair_id"] == sid and row["origin"] == side
                   and row["text_sha256"] == m[field] and row["lang"] == d["lang"]
                   and row["status"] == m[side + "_status"] == "ok"
                   and row["official"] == (m["status"] == "ok"), "Invalid held-out observation")
        restored.append(dict(source_id=sid, lang=d["lang"], sha256=d["sha256"],
                             quintile=d["quintile"], duplicate_group=d["duplicate_group"],
                             rank_sha256=rank, status="ok", run=run))
    replay = [dict(p) for p in restored]
    balance(replay)
    ensure({p["source_id"] for p in replay if p["status"] == "ok"} ==
           {p["source_id"] for p in official}, "Parent balance does not reproduce")
    return unique(restored)


class Study:
    def __init__(self, root):
        self.root = root
        base = root / "assessment" / GRID
        ensure(filehash(base / "language-grid-16.json") == GRID_SHA, "Historical grid drift")
        self.grid = read(base / "language-grid-16.json")
        ensure(filehash(base / "rosters.json") == self.grid["coverage"]["roster"], "Roster drift")
        self.old = read(base / "rosters.json")[RU]
        self.reference = {c["en"]: c["scores"] for c in self.grid["coverage"]["cells"]
                          if c["ru"] == RU}
        self.index, self.parents, self.lineage = {}, {}, {}
        self.signature = None

    def arm(self, name, lang="en"):
        if name not in self.parents:
            folder = self.root / "assessment" / identifier(name) / "whole"
            data, meta = load(folder)
            obs = meta["observations_sha256"]
            if name in self.grid["observation_hashes"]:
                ensure(obs == self.grid["observation_hashes"][name], "Archived input changed")
            if name == NEW50:
                ensure(obs == NEW50_SHA, "V34b check changed")
            parents, info = members(self.root, [name])
            if self.signature is None:
                self.signature = info["signature"]
            verify_group([data], parents, "whole", self.signature)
            self.index[name] = {(r["source_id"], r["origin"]): r for r in data}
            self.parents[name] = [dict(p, run=name) for p in parents]
            self.lineage[name] = dict(observations=obs, input=info["arms"][name]["input"],
                                      archive=meta["input"]["archive_sha256"])
        return [p for p in self.parents[name] if p["lang"] == lang]

    def same_templates(self, a, b):
        fingerprints = []
        for name in (a, b):
            folder = self.root / "lab/runs" / name / "result"
            path = folder / "generation/snapshot.json"
            protocol = english_protocol(read_record(path))
            self.lineage[name].update(snapshot=filehash(path), english_protocol=digest(protocol))
            fingerprints.append(protocol)
        ensure(fingerprints[0] == fingerprints[1], f"English template or setting drift: {a} / {b}")

    def unbalanced(self, name, lang):
        """Read the pre-balance measurement rows omitted by uncertainty.load."""
        self.arm(name, lang)
        folder = self.root / "assessment" / name / "whole"
        result = self.root / "lab/runs" / name / "result"
        lineage = read(folder / "summary.json")["input"]
        if name == RU:
            certified(self.root, RU)
        ensure(filehash(folder / "observations.jsonl") == self.lineage[name]["observations"]
               and filehash(result / "input/manifest.json") == lineage["input_manifest_sha256"]
               and filehash(result / "tables/memberships.csv") == lineage["memberships_sha256"],
               "Origin changed before balance")
        with (folder / "observations.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        index = {(r["source_id"], r["origin"]): r for r in rows}
        ensure(len(index) == len(rows), "Repeated observation")
        with (result / "tables/memberships.csv").open(encoding="utf-8-sig", newline="") as f:
            ps = before_balance(read(result / "input/manifest.json")["documents"],
                                list(csv.DictReader(f)), index, self.parents[name], name)
        verify_group([[index[p["source_id"], s] for p in ps for s in SIDES]],
                     ps, "whole", self.signature)
        self.index[name] = index
        self.lineage[name]["memberships"] = lineage["memberships_sha256"]
        return [p for p in ps if p["lang"] == lang]

    def evaluate(self, ru, en, label):
        parents = restrict(ru, en)
        ensure(len(parents) == 2 * len(ru), "Incomplete English support")
        sample = [self.index[p["run"]][p["source_id"], s] for p in parents for s in SIDES]
        verify_group([sample], parents, "whole", self.signature)
        record = {lang: independent([r for r in sample if r["lang"] == lang])
                  for lang in ("ru", "en")}
        record["all"] = independent(sample)
        record["en_counts"] = dict(Counter(p["run"] for p in parents if p["lang"] == "en"))
        record["en_quintiles"] = [sum(p["lang"] == "en" and p["quintile"] == q
                                     for p in parents) for q in range(1, 6)]
        if len(ru) == 59:
            check(record["ru"], self.grid["releases"][RU]["RU"])
            if label in self.old:
                ensure([p["source_id"] for p in parents] == self.old[label], "Old support drift")
                check(record["all"], self.reference[label])
        private = [dict(p, human=p["sha256"],
                        generated=self.index[p["run"]][p["source_id"], "generated"]["text_sha256"])
                   for p in parents]
        return record, private


def main(root, run, v10=None, p85=None):
    dest = root / "assessment" / identifier(run)
    dest.mkdir(exist_ok=False)
    study = Study(root)
    ru = study.arm(RU, "ru")
    ensure(len(ru) == 59, "Unexpected official V57 RU")
    rus = {"59": ru}
    reason = None
    try:
        full = study.unbalanced(RU, "ru")
        ensure(len(full) == 60 and {p["source_id"] for p in ru} < {p["source_id"] for p in full},
               "Cannot restore exactly one complete RU pair")
        rus["60"] = full
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
        reason = type(exc).__name__ + " during RU restoration"
        print("NO RU60, retaining official 59 only:", reason, str(exc), flush=True)

    ens = {name: study.arm(name) for name, scopes in study.grid["releases"].items()
           if scopes["EN"][0] >= 60}
    first, other = study.arm(V34B), study.arm(NEW50)
    ensure((len(first), len(other)) == (30, 50), "V34b coverage")
    study.same_templates(V34B, NEW50)
    ens["V34b-80"] = unique(first + other)
    for name, (origin, n, donor) in REPEATS.items():
        base = study.arm(origin)
        ensure(len(base) == n, "Repeat arm changed")
        study.same_templates(origin, donor)
        ens[name] = complete(base, ens[donor])
    for name, origin, n, new in (("V10-reconstructed", V10, 40, v10), ("V37b-P85", P85, 29, p85)):
        if new:
            base, extra = study.arm(origin), study.unbalanced(identifier(new), "en")
            ensure(len(base) == n and len(extra) == 60 - n, "Expected exact extension for " + name)
            study.same_templates(origin, new)
            ens[name] = unique(base + extra)

    save(dest / "inputs.json", dict(ru=rus, en=ens, sources=study.lineage))
    data, rosters = {}, {}
    for count, fixed in rus.items():
        data[count], rosters[count] = {}, {}
        for label, english in ens.items():
            rec, roster = study.evaluate(fixed, english, label)
            data[count][label], rosters[count][label] = rec, roster
            print(count, label, *["%.8f" % y for y in rec["all"][1:]], flush=True)
        ensure(len({tuple(d["ru"]) for d in data[count].values()}) == 1, "RU drift")
    save(dest / "rosters.json", rosters)
    summary = dict(run=run, sources=study.lineage, grid=GRID_SHA, code=filehash(Path(__file__)),
                   inputs=filehash(dest / "inputs.json"), rosters=filehash(dest / "rosters.json"),
                   signature=study.signature, ru60_error=reason, data=data)
    path = dest / "summary.json"
    save(path, summary)
    archive = Path.home() / ("scidat-" + run + "-" + filehash(path)[:10] + ".zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for item in (Path(__file__), path):
            z.write(item, item.name)
    print(archive.name, filehash(archive), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--id", required=True, type=identifier)
    cli.add_argument("--v10", type=identifier)
    cli.add_argument("--p85", type=identifier)
    args = cli.parse_args()
    os.umask(0o077)
    main(args.root.resolve(strict=True), args.id, args.v10, args.p85)
