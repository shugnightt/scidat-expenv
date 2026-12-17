"""One registered EN-only addition to the V10 *reconstruction* on the replay panel.

The balanced carrier pairs are copied from the verified V2 archive. They do
not enter the V57 comparison. No sources from the original 40 EN are reused.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from generation.records import digest
from pipeline.io import filehash, read
from pipeline.iteration import sources_from
from pipeline.segment_source import open_parent
from .materialize import edit
from .panel import ensure, normalized, put
from .replay_build import git
from .replication import CONTROL, STUDY, seal

RUN = "extend17-v10-replay40-v1"
BASE = "replay16-v10-80-v1"
ANCHOR = "iter057-serial120-v1"
ROOT = Path(__file__).resolve().parents[1]


def select(pool, roles, blocked):
    def identity(d):
        return d["source_id"], d["duplicate_group"], d["sha256"], normalized(d["text"])

    excluded = [set(v) for v in zip(*map(identity, blocked))]
    ensure(len(excluded) == 4, "Missing exclusion panel")
    eligible = []
    for doc in pool:
        rec = roles[doc["source_id"]]
        ensure(all(rec[k] == doc[k] for k in ("lang", "duplicate_group", "sha256", "quintile")),
               "Role drift")
        if rec["role"] == "train" and doc["is_test"] is False and all(
                v not in ex for v, ex in zip(identity(doc), excluded)):
            eligible.append(doc)
    picked = []
    for lang in ("ru", "en"):
        for q in range(1, 6):
            cell = [d for d in eligible if (d["lang"], d["quintile"]) == (lang, q)]
            ensure(len(cell) >= 4, "Insufficient train-only inputs")
            picked.extend(sorted(cell, key=lambda d: digest([RUN, "select", 42, d["source_id"]]))[:4])
    ensure(all(len(set(col)) == 40 for col in zip(*map(identity, picked))), "Repeated identity")
    return sorted(picked, key=lambda d: digest([RUN, "order", 42, d["source_id"]]))


def freeze(root):
    lab = root / "lab"
    inputs = {}
    for key in (BASE, ANCHOR, CONTROL):
        folder = lab / "runs" / key / "result/input"
        manifest, inputs[key] = sources_from(folder)
        with open_parent(lab / "exports" / (key + ".zip")) as parent:
            ensure(parent.run_id == key and parent.json("input/manifest.json") == manifest
                   and not parent.conditions["synthetic"], "Wrong source panel")
    role_path = root / "checks" / (STUDY + ".json")
    plan = read(role_path)
    ensure(filehash(lab / "runs" / CONTROL / "result/input/manifest.json") == plan["manifest_sha256"],
           "Training role source mismatch")
    chosen = select(inputs[CONTROL], plan["roles"], inputs[BASE] + inputs[ANCHOR])
    folder = root / "datasets" / RUN
    rows = [{k: v for k, v in d.items() if k != "text"} for d in chosen]
    manifest = dict(schema_version=1, dataset_id=RUN, count=40, languages=dict(ru=20, en=20),
                    documents=rows, selection=dict(
                        ru_carrier=CONTROL, en_reconstruction=BASE, excluded_panels=[BASE, ANCHOR],
                        roles=filehash(role_path), training_only=True, replacements=False,
                        rank="first four SHA256(canonical([RUN, 'select', 42, ID])) per language/quintile",
                        endpoints=["kl_tts", "abs(delta)", "kl_shuffle"]))
    for d in chosen:
        put(folder / d["path"], d["text"].encode())
    seal(folder / "manifest.json", manifest)
    ensure(sources_from(folder) == (manifest, chosen), "Input drift")


def verify(root, *, finished):
    from generation import runner
    from generation.limits import effective
    from generation.study_carrier import frozen_ru
    from .replay_audit import _inventory, _restore, _sessions

    cfg = runner.settings({})
    pair = read(ROOT / "prompts/pair.json")
    os.environ["SCIDAT_PARENT_WORKSPACE"] = str(root / "lab")
    with open_parent(root / "lab/exports" / (BASE + ".zip")) as parent:
        snap = parent.json("generation/snapshot.json")["record"]
        ensure(snap["config"] == cfg and snap["pair"] == pair and pair["key"] == "v10",
               "Unexpected replay protocol")
        ensure(cfg["concurrency"] == 20 and effective(cfg)["idle_seconds"] == 60
               and effective(cfg)["retry_seconds"] == 60 and cfg["article_max_completion_tokens"] == 65536
               and cfg["reasoning_effort"] == cfg["article_reasoning_effort"] == "max"
               and runner.MAX_REPLAY_ANSWERS == 6, "Transport/reasoning drift")
    manifest, docs = sources_from(root / "datasets" / RUN)
    en = [d for d in docs if d["lang"] == "en"]
    ru = [d for d in docs if d["lang"] == "ru"]
    ensure(len(ru) == len(en) == 20, "Wrong allocation")
    for d in en:
        body = runner.request(cfg, pair["summary"], "summary", d)
        ensure(body["messages"] and body["reasoning_effort"] == "max", "EN rendering")
    if not finished:
        ensure(len(frozen_ru(ru, root / "checks" / RUN / "ru")) == 20, "RU evidence")
        print("preflight OK: 20 EN max/max, 20 frozen carriers", flush=True)
        return
    result = root / "lab/runs" / RUN / "result"
    with open_parent(root / "lab/exports" / (RUN + ".zip")) as parent:
        ensure(parent.run_id == RUN and parent.json("input/manifest.json") == manifest, "Wrong export")
        names = _inventory(parent, result)
        sessions = _sessions(parent, names, 20)
        _, fresh = _restore(runner, result / "generation", en, cfg, False)
        all_rows = {r["source_id"]:r for r in parent.json("cohort.json")}
        ensure(len(all_rows) == 40, "Incomplete cohort")
        for sid, v in fresh.items():
            entry = all_rows[sid]
            ensure(entry["status"] == "ok" and v["article"].encode() == parent.bytes(entry["article_path"]),
                   "Wrong restored article")
    print("verified EN deliveries", len(fresh), "peak",
          max(s["peak_active_requests"] for s in sessions.values()), flush=True)


def prepare(root):
    freeze(root)
    src, dst = (root / "code" / key for key in (BASE, RUN))
    old = read(root / "checks" / (BASE + "-code.json"))
    ensure(not dst.exists() and git(src, "rev-parse", "HEAD") == old["git_head"]
           and not git(src, "status", "--porcelain", "--untracked-files=no")
           and not git(ROOT, "status", "--porcelain", "--untracked-files=no"), "Checkout mismatch")
    git(src, "clone", "-q", "--local", str(src), str(dst))
    ensure(git(dst,"rev-parse","HEAD") == old["git_head"], "Clone mismatch")
    gen = dst / "generation"
    shutil.copyfile(ROOT / "research_protocol/cross17_generation.py", gen / "study_carrier.py")
    edit(gen / "study_carrier.py", 'len(ru) == len(en) == 50 and len(sources) == 100, "Need real 50+50"',
         'len(ru) == len(en) == 20 and len(sources) == 40, "Need 20+20"')
    edit(gen / "study_carrier.py", 'config["reasoning_effort"] == "low"',
         'config["reasoning_effort"] == config["article_reasoning_effort"] == "max"')
    edit(gen / "study_carrier.py", 'config["article_max_completion_tokens"] == 32768',
         'config["article_max_completion_tokens"] == 65536')
    edit(gen / "study_carrier.py", 'len(rows) == 100', 'len(rows) == 40')
    it = dst / "pipeline/iteration.py"
    edit(it, "from generation.runner import generate\n"
         "from generation.study_reuse import previous_for_sources, verify_human",
         "from generation.study_carrier import generate, previous as previous_for_sources")
    edit(it, 'len(generated) != 80', 'len(generated) != 40')
    edit(it, '                            verify_human(result, records)\n', '')
    # The replay checkout supplies the exact version of the request renderer.
    shutil.copyfile(Path(__file__), dst / "research_protocol/extend17_v10.py")
    shutil.copyfile(ROOT / "research_protocol/replay_audit.py", dst / "research_protocol/replay_audit.py")
    for p in (it, gen/"study_carrier.py"):
        compile(p.read_text(encoding="utf-8"), str(p), "exec")
    git(dst, "add", "--", "generation/study_carrier.py", "pipeline/iteration.py",
        "research_protocol/extend17_v10.py", "research_protocol/replay_audit.py")
    env = os.environ.copy()
    owner = git(ROOT, "show", "-s", "--format=%an%x00%ae", "HEAD").split("\0")
    for role in ("AUTHOR", "COMMITTER"):
        env["GIT_" + role + "_NAME"], env["GIT_" + role + "_EMAIL"] = owner
    git(dst, "commit", "-qm", "Materialize " + RUN + " from " + old["git_head"], env=env)
    for path in (".runtime", ".env"):
        (dst / path).symlink_to((root / "release-validation" / path).resolve(strict=True))
    env["PYTHONPATH"] = str(dst)
    subprocess.run([sys.executable, "-B", "-m", "research_protocol.extend17_v10",
                    str(root), "--verify"], cwd=dst, check=True, env=env)
    seal(root/"checks"/(RUN + "-code.json"),
         dict(source=git(ROOT, "rev-parse", "HEAD"), base=old["git_head"], run_id=RUN,
              git_head=git(dst, "rev-parse", "HEAD"), pair=filehash(dst/"prompts/pair.json"),
              panel=filehash(root/"datasets"/RUN/"manifest.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--finished", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    if args.verify or args.finished:
        verify(args.root.resolve(strict=True), finished=args.finished)
    else:
        prepare(args.root.resolve(strict=True))
