"""Preserve the complete first release, adding only the next EN per incomplete slot."""
import csv
from collections import Counter
from io import StringIO
import os
from pathlib import Path
import shutil
import sys

from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, read, save, write_bytes
from pipeline.segment_source import documents, open_parent

FIRST = "cross17-v02ru-v34ben-100-v1"
RUN = "cross17-v02ru-v34ben-reserve-v1"


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def reserve(pool, roles, first, excluded, needed):
    from research_protocol.panel import normalized
    unavailable = set(excluded) | {d["source_id"] for d in first}
    # The complete control pool and development panel were deduplicated at intake.
    avoid = list(first) + [d for d in pool if d["source_id"] in excluded]
    groups = {d["duplicate_group"] for d in avoid}
    texts = {normalized(d["text"]) for d in avoid}
    candidates = []
    for d in pool:
        sid = d["source_id"]
        if (d["lang"] == "en" and roles[sid]["role"] == "train" and d["is_test"] is False
                and sid not in unavailable and d["duplicate_group"] not in groups
                and normalized(d["text"]) not in texts):
            check(all(d[key] == roles[sid][key] for key in ("lang", "sha256", "duplicate_group", "quintile")),
                  "Role drift")
            candidates.append(d)
    picked = []
    for q, count in sorted(needed.items()):
        cell = [d for d in candidates if d["quintile"] == q]
        check(len(cell) >= count, "Insufficient reserve")
        picked.extend(sorted(cell, key=lambda d: digest([FIRST, "select", 42, d["source_id"]]))[:count])
    return picked


def prepare(root):
    from pipeline.iteration import sources_from
    from research_protocol.cross17 import CONTROL, EN, RUN as original
    from research_protocol.materialize import ROOT, edit
    from research_protocol.panel import normalized, put
    from research_protocol.replay_build import git
    from research_protocol.replication import STUDY, seal

    check(original == FIRST, "Historical ID drift")
    work = root / "lab"
    initial, first = sources_from(root / "datasets" / FIRST)
    with open_parent(work / "exports" / (FIRST + ".zip")) as parent:
        check(parent.run_id == FIRST and initial == parent.json("input/manifest.json"), "Parent inputs")
        documents(parent)
        members = list(csv.DictReader(StringIO(parent.bytes("tables/memberships.csv").decode("utf-8-sig"))))
        failed = {r["source_id"]:r["reason"] for r in members if r["lang"] == "en" and r["status"] != "ok"}
        check(failed and all(r["reason"] != "language_balance" for r in members if r["lang"] == "en")
              and all(r["status"] == "ok" or r["reason"] == "language_balance"
                      for r in members if r["lang"] == "ru"), "Unexpected support")
        needed = Counter(d["quintile"] for d in first if d["source_id"] in failed)
        prior = parent.lineage
    roles = root / "checks" / (STUDY + ".json")
    check(filehash(roles) == initial["selection"]["roles"], "Role manifest changed")
    _, pool = sources_from(work / "runs" / CONTROL / "result/input")
    _, dev = sources_from(work / "runs" / EN / "result/input")
    old = set(initial["selection"]["old"])
    chosen = reserve(pool, read(roles)["roles"], first, old, needed)
    check(len(chosen) == len(failed), "Reserve size")
    all_docs = first + chosen
    previous = [d for d in pool + dev if d["source_id"] in old]
    combined = all_docs + previous
    check(len(previous) == 60 and len(combined) == len({normalized(d["text"]) for d in combined})
          == len({d["duplicate_group"] for d in combined}) == len({d["source_id"] for d in combined}),
          "Duplicate in extended support")
    path = root / "datasets" / RUN
    rows = [{k:v for k,v in d.items() if k != "text"} for d in all_docs]
    selection = dict(initial["selection"], parent=prior, failed=failed,
                     reserve=[d["source_id"] for d in chosen],
                     extension="Keep every first attempt. Next EN by original key in same stratum for each loss.")
    manifest = dict(initial, dataset_id=RUN, count=len(rows), languages=dict(ru=50, en=len(rows)-50),
                    documents=rows, selection=selection)
    for d in all_docs:
        put(path / d["path"], d["text"].encode())
    seal(path / "manifest.json", manifest)
    check(sources_from(path) == (manifest, all_docs), "Extended inputs")
    base = root / "code" / FIRST
    dst = root / "code" / RUN
    receipt = read(root / "checks" / (FIRST + "-code.json"))
    check(not dst.exists() and git(base, "rev-parse", "HEAD") == receipt["git_head"]
          and not git(ROOT, "status", "--porcelain", "--untracked-files=no"), "Checkout mismatch")
    git(ROOT, "clone", "-q", "--local", str(base), str(dst))
    check(git(dst, "rev-parse", "HEAD") == receipt["git_head"], "Checkout drift")
    shutil.copyfile(Path(__file__), dst / "generation/study_reserve.py")
    edit(dst / "pipeline/iteration.py", "from generation.study_cross17 import generate,",
         "from generation.study_reserve import generate,")
    check(filehash(dst / "prompts/pair.json") == receipt["pair"] and
          filehash(dst / "profiles/final.json") == receipt["profile"], "V34b settings changed")
    git(dst, "add", "--", "generation/study_reserve.py", "pipeline/iteration.py")
    owner = git(ROOT, "show", "-s", "--format=%an%x00%ae", "HEAD").split("\0")
    env = os.environ.copy()
    for role in ("AUTHOR", "COMMITTER"):
        env["GIT_" + role + "_NAME"], env["GIT_" + role + "_EMAIL"] = owner
    git(dst, "commit", "-qm", "Complete disjoint support from original ordering", env=env)
    for key in (".runtime", ".env"):
        (dst / key).symlink_to((root / "release-validation" / key).resolve(strict=True))
    seal(root / "checks" / (RUN + "-code.json"),
         dict(source=git(ROOT, "rev-parse", "HEAD"), git_head=git(dst, "rev-parse", "HEAD"),
              parent=receipt, panel=filehash(path / "manifest.json")))
    print("reserve", dict(needed), Counter(failed.values()), filehash(path / "manifest.json"), flush=True)


def base_path():
    return Path(os.environ["SCIDAT_PARENT_WORKSPACE"]).resolve(strict=True)


def generate(sources, output_dir, config, *, progress, synthetic=False):
    from generation.runner import generate as live
    check(not synthetic, "Requires real parent")
    result = output_dir.parent
    plan = read(result / "input/manifest.json")["selection"]
    dest = result / "provenance/first"
    with open_parent(base_path() / "exports" / (FIRST + ".zip")) as parent:
        check(parent.lineage == plan["parent"] and not parent.conditions["synthetic"]
              and parent.conditions["settings"] == read(result / "conditions.json")["settings"],
              "Parent conditions changed")
        for key in parent.files:
            if key.startswith(("generation/", "provenance/ru-v2/")):
                path = dest / key
                if not path.exists():
                    write_bytes(path, parent.bytes(key))
                check(filehash(path) == parent.files[key]["sha256"], "Evidence drift")
        save(dest / "lineage.json", parent.lineage)
        snapshot = read_record(dest / "generation/snapshot.json")
        check(snapshot["config"] == config and snapshot["pair"] == read(result / "implementation/prompts/pair.json"),
              "V34b drift")
        rows = {}
        for r in parent.json("cohort.json"):
            sid = r["source_id"]
            row = {k:r[k] for k in ("source_id", "lang", "reason", "status", "prompts_version",
                                     "article_meta", "summary_meta", "summary_screening")}
            home = dest if r["lang"] == "en" else dest / "provenance/ru-v2"
            for stage in ("summary", "article"):
                stage_dir = home / "generation/documents" / hexdigest(sid.encode()) / stage
                attempts = sorted(stage_dir.glob("attempt-*.json"))
                if not attempts:
                    check(stage == "article" and r["status"] == "excluded"
                          and r["article_meta"]["status"] == "not_generated", "Missing response")
                    row[stage] = ""
                    continue
                reply = read_record(attempts[-1])["response"]
                check(reply["meta"] == row[stage + "_meta"], "Changed reply")
                row[stage] = reply["normalized"]
            if r["status"] == "ok":
                check(row["article"].encode() == parent.bytes(r["article_path"]), "Article changed")
            rows[sid] = row
        check(len(rows) == 100 and {d["source_id"]:d["sha256"] for d in sources if d["source_id"] in rows}
              == {r["source_id"]:r["source_sha256"] for r in parent.json("cohort.json")}, "Source changed")
    extra = [s for s in sources if s["source_id"] not in rows]
    check(extra and all(s["lang"] == "en" for s in extra)
          and [s["source_id"] for s in extra] == plan["reserve"], "Wrong request inventory")
    rows.update({r["source_id"]:r for r in live(extra, output_dir, config, progress=progress)})
    return [rows[d["source_id"]] for d in sources]


def previous(result, parent, synthetic):
    check(not synthetic and parent is None, "Unexpected variant")
    base = base_path() / "runs" / FIRST / "result"
    with open_parent(base_path() / "exports" / (FIRST + ".zip")) as ref:
        check(ref.lineage == read(result / "provenance/first/lineage.json"), "Cache parent")
        for key, entry in ref.files.items():
            if key.startswith(("measurement-checkpoints/", "sentence-boundaries/", "transformations/")):
                check(filehash(base / key) == entry["sha256"], "Cache file changed")
    return base


if __name__ == "__main__":
    os.umask(0o077)
    prepare(Path(sys.argv[1]).resolve(strict=True))
