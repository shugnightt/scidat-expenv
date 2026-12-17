"""Materialize the registered V57 RU / V34b EN whole-document run on the lab host.

Run from the pinned driver with its checkout on PYTHONPATH. The policy module is
an explicit, hashed input. Preflight re-renders archived payloads without a client.
"""
import argparse
from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import shutil
import subprocess
import sys

from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, identifier, read, save
from research_protocol import replay_build, replay_serial
from research_protocol.materialize import edit
from research_protocol.replication import seal

REF = "3182ec8c2bbda686af2598f77697076f0f010ab7"
RU = "iter057-serial120-v1"
EN = "iter034b-commission60-v1"
SUMMARY = {"ru": "iter042-plain120-v1", "en": "iter034-commission60-v1"}
CAP = {"ru": 65536, "en": 32768}
DEADLINE = {"ru": 7200, "en": 3600}
git = replay_build.git


def require(ok, message):
    if not ok:
        raise ValueError(message)


def serial_pair():
    return dict(deepcopy(replay_serial.ARMS["v57"]), id=replay_serial.PAIR_ID, key="v57")


def forms(name, panel_id):
    pair = serial_pair()
    require(digest(pair) == replay_serial.PAIR_SHA, "V57 changed")
    source = read(Path(replay_build.__file__).with_name("commission.json"))
    require(source["summary"] == pair["summary"], "Unexpected brief")
    pair["article"]["en"] = source["article"]["en"]
    pair["continuation"].pop("en")
    pair["delivery"].pop("en")
    pair.update(id="scidat-" + name, panel=panel_id, key="night18", process="mixed", extra="ru-serial",
                note="Fresh V57 RU in two turns, original V34b EN in one. "
                     "Preserve raw replies and record the English rendering separately.",
                parents={"ru": RU, "en": EN}, article_caps=CAP)
    return pair


_ROUTE = '''
def serial_reason(stage, response, source, screen, opening):
    from .night18_quality import reason_en, reason_ru
    if source["lang"] == "ru":
        return reason_ru(stage, response, source, screen, opening)
    check(source["lang"] == "en" and stage in ("summary","article"), "Bad EN stage")
    return reason_en(stage, response, source, screen)


def english_delivery(response):
    from .night18_quality import render_en
    from . import night18_quality
    from pipeline.io import filehash
    from pathlib import Path
    raw_digest = digest(response)
    body = render_en(response)
    check(digest(response) == raw_digest and isinstance(body, str) and body.strip(),
          "English rendering changed evidence or produced an empty document")
    meta = dict(response["meta"], rendering=dict(
        policy=filehash(Path(night18_quality.__file__)), response=raw_digest,
        before=hexdigest(response["normalized"].encode()), after=hexdigest(body.encode())))
    return body, meta
'''


def configure(dst, name, policy, manifest):
    replay_build.configure(dst, serial_pair())
    pair = forms(name, manifest["dataset_id"])
    gen = dst / "generation"
    shutil.copyfile(policy, gen / "night18_quality.py")
    save(dst / "prompts/pair.json", pair)
    runner = gen / "runner.py"
    renderer = gen / "study_render.py"
    edit(renderer, replay_serial._REASON, _ROUTE)
    edit(renderer, replay_serial.PAIR_SHA, digest(pair))
    edit(renderer, 'pair["process"]=="serial"', 'pair["process"]=="mixed"')
    edit(renderer, 'set(pair[stage])=={"ru","en"}',
         'set(pair[stage])==({"ru"} if stage=="continuation" else {"ru","en"})')
    edit(renderer, '    if stage=="opening":', '''    if source["lang"]=="en":
        check(stage=="article" and "opening" not in row,"Unexpected EN turn")
        return request(config,pair["article"],"article",source,row["summary"])
    if stage=="opening":''')
    # One runner and one shared queue. Language-specific caps belong in the
    # actual transport payload as well as in the run's generation defaults.
    defaults = gen / "defaults.json"
    save(defaults, dict(read(defaults), author_caps=CAP, stream_deadlines=DEADLINE))
    edit(gen / "protocol.py", 'body["max_completion_tokens"] = config["article_max_completion_tokens"]',
         'body["max_completion_tokens"] = config["author_caps"][source["lang"]]')
    edit(runner, 'session.config["stream_deadline_seconds"]',
         'session.config["stream_deadlines"][session.sources[self.sid]["lang"]]')
    edit(runner, '"fresh80-development-v1"', repr(manifest["dataset_id"]))
    edit(runner, '        if job.name in ("opening", "article"):',
         '        if self.sources[job.sid]["lang"] == "ru" and job.name in ("opening", "article"):')
    edit(runner, '                self.stage(job.sid, "opening")',
         '                self.stage(job.sid, "opening" if row["lang"] == "ru" else "article")')
    edit(runner, '        row[job.name + "_meta"] = response["meta"]',
         '''        row[job.name + "_meta"] = response["meta"]
        if job.name == "article" and row["lang"] == "en":
            from .study_render import english_delivery
            row["article"], row["article_meta"] = english_delivery(response)''')
    edit(dst / "pipeline/segment_source.py", '        verify_delivery(parent, article)',
         '        if article["lang"] == "ru":\n            verify_delivery(parent, article)')
    # Keep the replay GPU lock, shared client lock, journalling and retry policy.
    # This fresh panel has no relationship with the older 80-document H cache.
    it = dst / "pipeline/iteration.py"
    edit(it, 'from generation.study_reuse import previous_for_sources, verify_human\n', '')
    edit(it, 'synthetic=args.synthetic, previous=previous_for_sources(result, parent, args.synthetic))\n'
             '                            verify_human(result, records)',
         'synthetic=args.synthetic, previous=parent)')
    size = len(manifest["documents"])
    edit(it, 'len(generated) != 80', f'len(generated) != len(sources) or len(sources) != {size}')
    for folder in (gen, dst / "pipeline"):
        for path in folder.glob("*.py"):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")


def _archive_render(root, lang, cfg, pair, request_for):
    """Check all extant writer requests and the inherited first-stage inputs."""
    from pipeline.iteration import sources_from
    run = RU if lang == "ru" else EN
    runs = root / "lab/runs"
    old = runs / run / "result"
    snap = read_record(old / "generation/snapshot.json")
    require(not snap["synthetic"] and digest(snap["pair"]) == snap["pair_sha256"], "Bad parent")
    for slot in ("summary", "article", "continuation") if lang == "ru" else ("summary", "article"):
        require(snap["pair"][slot][lang] == pair[slot][lang], "Template changed " + lang + slot)
    orig = snap["config"]
    require(orig["article_max_completion_tokens"] == CAP[lang] and
            orig["stream_deadline_seconds"] == DEADLINE[lang] and
            orig.get("article_reasoning_effort", "low") == "low" and
            all(orig.get(k) == cfg.get(k) for k in ("reasoning_effort", "model", "temperature",
                                                     "top_p", "seed")), "Historical defaults differ")
    totals = Counter()
    for doc in sources_from(old / "input")[1]:
        if doc["lang"] != lang:
            continue
        key = "generation/documents/" + hexdigest(doc["source_id"].encode())
        row = {}
        for stage in (("summary", "opening", "article") if lang == "ru" else ("summary", "article")):
            folder = old / key / stage
            if not (folder / "request.json").exists():
                break
            original = read_record(folder / "request.json")
            require(original["source_id"] == doc["source_id"] and original["stage"] == stage
                    and request_for(stage, doc, row) == original["payload"], "Archived request drift")
            totals[stage] += 1
            if stage != "article":
                if stage == "summary":
                    folder = runs / SUMMARY[lang] / "result" / key / stage
                trials = sorted(folder.glob("attempt-*.json"))
                require(trials, "Missing historical intermediate")
                reply = read_record(trials[-1])
                require(reply["state"] == "succeeded", "Missing historical reply")
                row[stage] = reply["response"]["normalized"]
    n = 60 if lang == "ru" else 30
    require(totals["summary"] == n and totals["article"] > 0 and
            totals["opening"] == (n if lang == "ru" else 0), "Incomplete historical renders")
    return dict(totals)


def verify(root, name):
    from generation import runner
    from generation.limits import effective
    from generation.night18_quality import reason_en, reason_ru, render_en
    from generation.study_render import payload_for
    from pipeline.iteration import settings, sources_from
    dst = root / "code" / name
    require(Path(runner.__file__).resolve().parent == dst / "generation", "Wrong implementation")
    pair = read(dst / "prompts/pair.json")
    runner.validate_pair(pair)
    manifest, docs = sources_from(root / "datasets" / name)
    require(pair == forms(name, manifest["dataset_id"]), "Changed protocol")
    cfg = settings(None)["generation"]
    require(cfg == runner.settings({}) and cfg["concurrency"] == 20 and
            cfg["reasoning_effort"] == cfg["article_reasoning_effort"] == "low" and
            cfg["temperature"] is cfg["top_p"] is None and cfg["seed"] == 42 and
            cfg["author_caps"] == CAP and cfg["stream_deadlines"] == DEADLINE and
            effective(cfg)["idle_seconds"] == effective(cfg)["retry_seconds"] == 60 and
            runner.MAX_REPLAY_ANSWERS == 6 and all(map(callable, (reason_en, reason_ru, render_en))),
            "Generation policy mismatch")
    n = len(docs) // 2
    require(n >= 2 and Counter(d["lang"] for d in docs) == {"ru": n, "en": n}, "Unbalanced input")

    def request_for(stage, doc, row):
        body = payload_for(runner.request, cfg, pair, stage, doc, row)
        require(body["reasoning_effort"] == "low" and body["seed"] == 42 and
                "temperature" not in body and "top_p" not in body and len(body["messages"]) == 2 and
                body.get("max_completion_tokens") == (None if stage == "summary" else CAP[doc["lang"]]),
                "Wire budget mismatch")
        return body

    history = {lang: _archive_render(root, lang, cfg, pair, request_for) for lang in ("ru", "en")}
    for d in docs:
        row = {"summary": "S_{text}_42", "opening": "P_{prior}_42"} if d["lang"] == "ru" else {"summary": "S_{text}_42"}
        first = request_for("summary", d, {})
        require(first["messages"][-1]["content"].endswith(d["text"]), "Source truncation")
        for stage in (("opening", "article") if d["lang"] == "ru" else ("article",)):
            content = request_for(stage, d, row)["messages"][-1]["content"]
            require(row["summary"] in content and
                    (stage != "article" or d["lang"] != "ru" or row["opening"] in content),
                    "Lost intermediate input")
    print(f"Preflight {n}+{n}, 20/60, historical renders", history, flush=True)


def build(root, name, policy_dir):
    os.umask(0o077)
    root, name = Path(root).resolve(strict=True), identifier(name)
    src = replay_build.ROOT
    dst = root / "code" / name
    receipt = root / "checks" / (name + "-code.json")
    policy = Path(policy_dir).resolve(strict=True) / "night18_quality.py"
    panel = root / "datasets" / name / "manifest.json"
    policy_sha, panel_sha = filehash(policy), filehash(panel)
    require(git(src, "rev-parse", "HEAD") == REF and
            not git(src, "status", "--porcelain", "--untracked-files=no"), "Need clean pinned driver")
    require(not dst.exists() and not dst.is_symlink() and not receipt.exists(), "Use a fresh run ID")
    git(src, "clone", "-q", "--local", str(src), str(dst))
    require(git(dst, "rev-parse", "HEAD") == REF, "Clone drift")
    configure(dst, name, policy, read(panel))
    require(filehash(dst / "generation/night18_quality.py") == policy_sha, "Policy drift")
    shutil.copyfile(Path(__file__), dst / "research_protocol/night18_build.py")
    for f in (".runtime", ".env"):
        (dst / f).symlink_to((root / "release-validation" / f).resolve(strict=True))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(dst)
    subprocess.run([sys.executable, "-B", "-m", "research_protocol.night18_build",
                    str(root), name, "--verify"], cwd=dst, env=env, check=True)
    require(filehash(panel) == panel_sha, "Source panel changed")
    git(dst, "add", "--", "generation", "pipeline/iteration.py", "pipeline/segment_source.py",
        "transforms/dictionaries.py", "prompts/pair.json", "research_protocol/night18_build.py")
    owner, email = git(src, "show", "-s", "--format=%an%x00%ae", REF).split("\0")
    for role in ("AUTHOR", "COMMITTER"):
        env["GIT_" + role + "_NAME"], env["GIT_" + role + "_EMAIL"] = owner, email
    git(dst, "commit", "-qm", "Materialize " + name + " from " + REF, env=env)
    seal(receipt, dict(source=REF, run_id=name, git_head=git(dst, "rev-parse", "HEAD"),
                       panel=panel_sha, policy=policy_sha, pair=filehash(dst / "prompts/pair.json"),
                       profile=filehash(dst / "profiles/final.json"), builder=filehash(Path(__file__))))
    return dst


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("name")
    cli.add_argument("--policy-dir", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        verify(args.root.resolve(strict=True), identifier(args.name))
    elif args.policy_dir:
        print(build(args.root, args.name, args.policy_dir))
    else:
        cli.error("--policy-dir is required to build")
