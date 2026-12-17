"""Freeze a disjoint 50+50 panel and build the V2 RU / original V34b EN checkout."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from generation.records import digest, read_record
from pipeline.io import filehash, read
from pipeline.iteration import sources_from
from .materialize import ROOT, continue_commission, edit, fast_dictionary
from .panel import ensure, normalized, put
from .replay_build import git
from .replication import CONTROL, STUDY, seal

RUN = "cross17-v02ru-v34ben-100-v1"
EN = "iter034b-commission60-v1"
HISTORY = "whole-language-coverage-16-v1"


def sample(pool, roles, old):
    """Only prespecified input metadata and historic membership. No outcomes."""
    def identity(d):
        return d["source_id"], d["duplicate_group"], d["sha256"], normalized(d["text"])

    excluded = [set(col) for col in zip(*map(identity, old))]
    ensure(len(excluded) == 4 and all(len(col) == 60 for col in excluded), "Old support")
    eligible = []
    for doc in pool:
        sid = doc["source_id"]
        role = roles[sid]
        ensure(all(doc[k] == role[k] for k in ("lang", "quintile", "sha256", "duplicate_group")),
               "Role manifest drift")
        if (role["role"] == "train" and doc["is_test"] is False
                and all(v not in ids for v, ids in zip(identity(doc), excluded))):
            eligible.append(doc)
    chosen, counts = [], {}
    for lang in ("ru", "en"):
        for q in range(1, 6):
            cell = [d for d in eligible if (d["lang"], d["quintile"]) == (lang, q)]
            counts[lang + str(q)] = len(cell)
            ensure(len(cell) >= 10, "Insufficient support in a prespecified cell")
            chosen.extend(sorted(cell, key=lambda d: digest([RUN, "select", 42, d["source_id"]]))[:10])
    ensure(all(len(set(col)) == 100 for col in zip(*map(identity, chosen))), "Repeated identity")
    return sorted(chosen, key=lambda d: digest([RUN, "order", 42, d["source_id"]])), counts


def freeze(root):
    from .language_grid import restrict
    from .paired_grid import members
    runs = root / "lab/runs"
    manifests, docs = zip(*(sources_from(runs / key / "result/input") for key in (CONTROL, EN)))
    p = root / "checks" / (STUDY + ".json")
    plan = read(p)
    ensure(filehash(runs / CONTROL / "result/input/manifest.json") == plan["manifest_sha256"],
           "Control input changed")
    old = restrict(*(members(root, [k])[0] for k in (CONTROL, EN)))
    roster = root / "assessment" / HISTORY / "rosters.json"
    old_ids = [d["source_id"] for d in old]
    ensure(old_ids == read(roster)[CONTROL][EN], "Wrong historical cross")
    prior = [d for group in docs for d in group if d["source_id"] in old_ids]
    chosen, counts = sample(docs[0], plan["roles"], prior)
    directory = root / "datasets" / RUN
    rows = [{k: v for k,v in d.items() if k != "text"} for d in chosen]
    manifest = dict(schema_version=1, dataset_id=RUN, count=100, languages=dict(ru=50, en=50),
                    documents=rows, selection=dict(
                        ru_frozen=CONTROL, en_protocol=EN, old=old_ids, roster=filehash(roster),
                        roles=filehash(p), control_manifest=plan["manifest_sha256"], eligible=counts,
                        rule="train only, no test, exclude old IDs, groups, hashes, NFKC folded text. "
                             "First ten SHA256(canonical([run, 'select', 42, id])) per language/quintile",
                        endpoints=["kl_tts", "abs(delta)", "kl_shuffle"], no_replacement=True))
    for d in chosen:
        put(directory / d["path"], d["text"].encode())
    seal(directory / "manifest.json", manifest)
    ensure(sources_from(directory) == (manifest, chosen), "Panel integrity")
    print("sealed", RUN, counts, filehash(directory / "manifest.json"), flush=True)


def validate(root):
    from generation.protocol import request, settings, validate_pair
    from generation.limits import effective
    from generation.study_cross17 import frozen_ru
    from pipeline.segment_source import open_parent

    manifest, group = sources_from(root / "datasets" / RUN)
    pair, cfg = read(ROOT / "prompts/pair.json"), settings({})
    validate_pair(pair)
    old = root / "lab/runs" / EN / "result"
    with open_parent(root / "lab/exports" / (EN + ".zip")) as parent:
        ensure(parent.run_id == EN and not parent.conditions["synthetic"], "Wrong V34b")
        name = "generation/snapshot.json"
        ensure(filehash(old / name) == parent.files[name]["sha256"], "Historical snapshot changed")
        snap = read_record(old / name)
        ensure(pair == snap["pair"] and cfg == snap["config"], "V34b templates or parameters differ")
        ensure(cfg["concurrency"] == 20 and effective(cfg)["idle_seconds"] == 60
               and effective(cfg)["retry_seconds"] == 60, "Transport caps")
        # Render the two original stages and compare every historical EN request.
        from pipeline.io import hexdigest
        n = 0
        for d in sources_from(old / "input")[1]:
            if d["lang"] != "en":
                continue
            prefix = "generation/documents/" + hexdigest(d["source_id"].encode()) + "/"
            for stage in ("summary", "article"):
                original = parent.json(prefix + stage + "/request.json")["record"]["payload"]
                summary = None
                if stage == "article":
                    trials = sorted(k for k in parent.files if k.endswith(".json") and
                                    (prefix + "summary/attempt-") in k)
                    ensure(trials, "Missing historical intermediate reply")
                    summary = parent.json(trials[-1])["record"]["response"]["normalized"]
                ensure(request(cfg, pair[stage], stage, d, summary) == original, "V34b request drift")
                n += 1
        ensure(n == 60, "Incomplete historical renders")
    for d in group:
        if d["lang"] == "en":
            ensure(request(cfg, pair["summary"], "summary", d)["messages"], "Missing input")
    os.environ["SCIDAT_PARENT_WORKSPACE"] = str(root / "lab")
    rows = frozen_ru([d for d in group if d["lang"] == "ru"], root / "checks" / RUN / "ru")
    ensure(len(rows) == 50 and all(r["status"] == "ok" for r in rows), "RU preflight")
    print("verified 50 archived RU, 50 new EN inputs and 60 historical EN requests", flush=True)


def prepare(root):
    freeze(root)
    dst = root / "code" / RUN
    ensure(not dst.exists() and not git(ROOT, "status", "--porcelain", "--untracked-files=no"),
           "Need fresh target and clean source")
    ref = git(ROOT, "rev-parse", "HEAD")
    git(ROOT, "clone", "-q", "--local", str(ROOT), str(dst))
    ensure(git(dst, "rev-parse", "HEAD") == ref, "Checkout drift")
    continue_commission(dst, inherit=False)
    fast_dictionary(dst)
    shutil.copyfile(Path(__file__).with_name("cross17_generation.py"), dst / "generation/study_cross17.py")
    it = dst / "pipeline/iteration.py"
    edit(it, "from generation.runner import generate",
         "from generation.study_cross17 import generate, previous as cross_previous")
    edit(it, "synthetic=args.synthetic, previous=parent)",
         "synthetic=args.synthetic, previous=cross_previous(result, parent, args.synthetic))")
    git(dst, "add", "--", "generation", "pipeline/iteration.py", "transforms/dictionaries.py", "prompts/pair.json")
    env = os.environ.copy()
    owner = git(ROOT, "show", "-s", "--format=%an%x00%ae", ref).split("\0")
    for role in ("AUTHOR", "COMMITTER"):
        env["GIT_" + role + "_NAME"], env["GIT_" + role + "_EMAIL"] = owner
    git(dst, "commit", "-qm", "Materialize " + RUN + " from " + ref, env=env)
    for path in (".runtime", ".env"):
        (dst / path).symlink_to((root / "release-validation" / path).resolve(strict=True))
    env["PYTHONPATH"] = str(dst)
    subprocess.run([sys.executable, "-B", "-m", "research_protocol.cross17", str(root), "--verify"],
                   cwd=dst, check=True, env=env)
    seal(root / "checks" / (RUN + "-code.json"),
         dict(source=ref, run_id=RUN, git_head=git(dst, "rev-parse", "HEAD"),
              pair=filehash(dst / "prompts/pair.json"), profile=filehash(dst / "profiles/final.json"),
              panel=filehash(root / "datasets" / RUN / "manifest.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    (validate if args.verify else prepare)(args.root.resolve(strict=True))
