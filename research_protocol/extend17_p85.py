"""Recover a frozen English top_p=0.85 extension. No model transport.

The large historical P85 run did not produce a verified ZIP. Verify its
checkpoints against the signed-off V38 material before freezing any subset.
The 31 RU controls are only for the measurement pipeline, not the V57 cross.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import sys

from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, read, save, write_bytes
from pipeline.segment_source import open_parent

RUN = "extend17-p85-frozen62-v1"
LARGE = "night14-p85-large-260-v1"
SMALL = "night14-p85-60-v1"
SERIAL = "iter057-serial120-v1"
FRESH = "iter038-plain260-v1"
CONTROL = "iter002-control260-v1"
STUDY = "study260-replication-v1"
QUOTAS = (7, 6, 6, 6, 6)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def choose(pool, roles, prior, finishes):
    """Keep the original stratum. Never consult scores or generated content."""
    from research_protocol.panel import normalized

    def identity(d):
        return d["source_id"], d["duplicate_group"], d["sha256"], normalized(d["text"])

    excluded = [set(values) for values in zip(*map(identity, prior))]
    check(len(excluded) == 4, "Missing exclusion panel")
    eligible, audit = {}, {}
    for d in pool:
        sid = d["source_id"]
        role = roles[sid]
        check(sid not in audit and all(d[k] == role[k] for k in
              ("lang", "quintile", "sha256", "duplicate_group")), "Control manifest drift")
        status = "not_selected"
        if role["role"] != "train" or d["is_test"] is not False:
            status = "held_out"
        elif any(k in ids for k, ids in zip(identity(d), excluded)):
            status = "overlap"
        elif d["lang"] == "en" and finishes[sid] != "stop":
            status = "incomplete"
        else:
            eligible.setdefault((d["lang"], d["quintile"]), []).append(d)
        audit[sid] = dict(lang=d["lang"], quintile=d["quintile"], role=role["role"],
                          p85=finishes[sid], disposition=status)
    chosen = []
    for lang in ("ru", "en"):
        for q, n in enumerate(QUOTAS, 1):
            cell = eligible.get((lang, q), [])
            check(len(cell) >= n, f"Insufficient eligible {lang} quintile {q}")
            chosen.extend(sorted(cell, key=lambda x: digest([RUN, "select", 42, x["source_id"]]))[:n])
    check(all(len(set(col)) == len(chosen) for col in zip(*map(identity, chosen))), "Repeated identity")
    for d in chosen:
        audit[d["source_id"]]["disposition"] = "p85_en" if d["lang"] == "en" else "v2_control_ru"
    return sorted(chosen, key=lambda x: digest([RUN, "order", 42, x["source_id"]])), audit


def stage(folder, sid, stage_name, signature, payload, *, inherited=False):
    """Verify every attempt, including failed attempts before the final response."""
    directory = folder / "generation/documents" / hexdigest(sid.encode()) / stage_name
    key = digest(dict(snapshot_sha256=signature, source_id=sid, stage=stage_name,
                      request_sha256=digest(payload)))
    path = directory / "request.json"
    check(read_record(path) == dict(source_id=sid, stage=stage_name, stage_sha256=key,
                                    payload=payload), "Historical wire request mismatch")
    attempts = sorted(directory.glob("attempt-*.json"))
    if inherited:
        check(not attempts, "Unexpected live repetition of inherited summary")
        return None, [path]
    check(attempts, "Missing stage attempts")
    for number, attempt in enumerate(attempts, 1):
        row = read_record(attempt)
        check(attempt.name == f"attempt-{number:06d}.json" and row["stage_sha256"] == key
              and row["attempt"] == number and row["state"] in
              ({"succeeded"} if number == len(attempts) else {"failed", "started"}),
              "Inconsistent historical attempts")
    answer = row["response"]
    check(" ".join(answer["raw"].split()) == answer["normalized"], "Historical answer mismatch")
    return answer, [path, *attempts]


def snapshot(directory, pool):
    from generation.protocol import source_inventory
    path = directory / "generation/snapshot.json"
    snap = read_record(path)
    cond = read(directory / "conditions.json")
    check(not snap["synthetic"] and not cond["synthetic"] and cond["run_id"] == directory.parent.name
          and snap["config"] == cond["settings"]["generation"]
          and snap["sources"] == source_inventory(pool)
          and snap["pair_sha256"] == digest(snap["pair"])
          and snap["pair"] == read(directory / "implementation/prompts/pair.json"), "Invalid snapshot")
    return snap


def audit_large(work, pool, config, pair):
    """Read the unfinished run without sending any queue completion signal."""
    from generation.protocol import request
    base = work / "runs" / FRESH / "result"
    large = work / "runs" / LARGE / "result"
    orig, snap = snapshot(base, pool), snapshot(large, pool)
    check(snap["config"] == dict(orig["config"], article_sampling={"top_p": 0.85})
          and all(snap["pair"][s] == pair[s] == orig["pair"][s] for s in ("article", "summary"))
          and config["article_sampling"] == {"top_p": 0.85}, "P85 protocol mismatch")
    sig, parent_sig = digest(snap), digest(orig)
    paths = [large / "conditions.json", large / "generation/snapshot.json"]
    cohort = {d["source_id"]: d for d in read(large / "cohort.json")}
    paths.append(large / "cohort.json")
    check(len(cohort) == len(pool) == 260, "Missing original assignment")
    finished, evidence, answers = {}, {}, {}
    with open_parent(work / "exports" / (FRESH + ".zip")) as parent:
        check(parent.run_id == FRESH and not parent.conditions["synthetic"], "Wrong V38 receipt")
        original_files = [base / "generation/snapshot.json", base / "conditions.json"]
        for doc in pool:
            sid = doc["source_id"]
            old = cohort[sid]
            check(old["lang"] == doc["lang"] and old["source_sha256"] == doc["sha256"]
                  and old["duplicate_group"] == doc["duplicate_group"], "Wrong P85 source")
            brief_query = request(config, pair["summary"], "summary", doc)
            brief, first = stage(base, sid, "summary", parent_sig, brief_query)
            original_files.extend(first)
            _, inherited = stage(large, sid, "summary", sig, brief_query, inherited=True)
            check(brief["meta"]["finish_reason"] == "stop" and old["summary_meta"] == brief["meta"]
                  and old["summary_chars"] == len(brief["normalized"]), "Wrong V38 summary")
            files = list(inherited)
            if old["reason"] and old["article_meta"].get("finish_reason") is None:
                check(old["status"] == "excluded" and
                      not (inherited[0].parent.parent / "article/request.json").exists(), "Missing writer")
                finished[sid] = "not_requested"
            else:
                query = request(config, pair["article"], "article", doc, brief["normalized"])
                baseline = dict(query)
                check(baseline.pop("top_p") == 0.85 and "temperature" not in baseline, "Wrong sampler")
                original = base / "generation/documents" / hexdigest(sid.encode()) / "article/request.json"
                original_files.append(original)
                check(read_record(original)["payload"] == baseline, "Different V38 author input")
                answer, history = stage(large, sid, "article", sig, query)
                files.extend(history)
                finished[sid] = answer["meta"]["finish_reason"]
                check(old["article_meta"] == answer["meta"] and
                      (old["status"] == "ok") == (finished[sid] == "stop"), "P85 outcome mismatch")
                if finished[sid] == "stop":
                    text = answer["normalized"]
                    check(text and not old["reason"] and old["article_path"] == "corpus/" + sid + ".txt"
                          and hexdigest(text.encode()) == old["article_sha256"]
                          and (large / old["article_path"]).read_bytes() == text.encode(),
                          "P85 corpus text mismatch")
                    answers[sid] = (old, brief, answer, first, files)
            evidence[sid] = {p.relative_to(large).as_posix(): filehash(p) for p in files}
        for path in original_files:
            check(filehash(path) == parent.files[path.relative_to(base).as_posix()]["sha256"],
                  "V38 checkpoint differs from verified release")
        lineage = parent.lineage
    check(Counter(finished.values()) == {"stop": 257, "length": 2, "not_requested": 1},
          "Unexpected historical P85 disposition")
    evidence["run"] = {p.relative_to(large).as_posix(): filehash(p) for p in paths}
    return finished, answers, dict(v38=lineage, p85=evidence, protocol=sig)


def panel(root, config):
    from generation.protocol import PAIR_PATH, validate_pair
    from pipeline.iteration import sources_from
    work = root / "lab"
    runs = work / "runs"
    roles_path = root / "checks" / (STUDY + ".json")
    plan = read(roles_path)
    mf = runs / CONTROL / "result/input/manifest.json"
    check(plan["manifest_sha256"] == filehash(mf) and all(filehash(
          runs / name / "result/input/manifest.json") == filehash(mf) for name in (LARGE, FRESH)),
          "Different source panel")
    pool = sources_from(mf.parent)[1]
    prior, hashes = [], {}
    for run in (SMALL, SERIAL):
        directory = runs / run / "result/input"
        hashes[run] = filehash(directory / "manifest.json")
        previous = sources_from(directory)[1]
        prior.extend(d for d in previous if run == SMALL or d["lang"] == "ru")
    check(len(prior) == 120, "Missing prior P85 or V57 assignments")
    pair = read(PAIR_PATH)
    validate_pair(pair)
    small = read_record(runs / SMALL / "result/generation/snapshot.json")
    check(all(pair[k] == small["pair"][k] for k in ("summary", "article"))
          and small["config"]["article_sampling"] == {"top_p": 0.85}, "Different small P85")
    finished, answers, lineage = audit_large(work, pool, config, pair)
    selected, audit = choose(pool, plan["roles"], prior, finished)
    lineage.update(census=audit, roles=filehash(roles_path), control_manifest=filehash(mf),
                   excluded_panels=hashes, parent=LARGE, parent_verified_zip=False,
                   live_requests=0, selected=[d["source_id"] for d in selected])
    manifest = dict(schema_version=1, dataset_id=RUN, count=62, languages={"ru": 31, "en": 31},
                    documents=[{k: v for k, v in d.items() if k != "text"} for d in selected],
                    selection=dict(ru=CONTROL, en=LARGE, audit_sha256=digest(lineage), seed=42,
                                   per_language_quintiles=list(QUOTAS),
                                   rule="train non-test. Exclude prior IDs/groups/SHA/NFKC. "
                                        "EN stop only. Rank SHA256([run,select,42,source_id])."))
    return manifest, selected, answers, lineage


def copy_evidence(source, target):
    if not target.exists():
        write_bytes(target, source.read_bytes())
    check(filehash(source) == filehash(target), "Conflicting frozen evidence")


def generate(sources, output_dir, config, *, progress, synthetic=False):
    """Rather than contacting a model, only accept the sealed inputs and original records."""
    from generation.study_cross17 import archive_root, frozen_ru
    work = archive_root()
    result = output_dir.parent
    check(not synthetic and read(result / "conditions.json")["run_id"] == RUN, "Wrong recovery mode")
    manifest, group, answers, lineage = panel(work.parent, config)
    check(read(result / "input/manifest.json") == manifest and group == sources, "Frozen panel changed")
    provenance = result / "provenance"
    save(provenance / "p85.json", lineage)
    rows = frozen_ru([d for d in group if d["lang"] == "ru"], provenance / "ru-v2")
    base = work / "runs" / FRESH / "result"
    large = work / "runs" / LARGE / "result"
    # Keep both original inventories intact. The summary attempts belong to V38.
    for origin, target in ((base, provenance / FRESH), (large, result)):
        copy_evidence(origin / "generation/snapshot.json", target / "generation/snapshot.json")
    for d in group:
        if d["lang"] != "en":
            continue
        old, brief, answer, first, files = answers[d["source_id"]]
        for path in first:
            copy_evidence(path, provenance / FRESH / path.relative_to(base))
        for path in files:
            copy_evidence(path, result / path.relative_to(large))
        row = {k: old[k] for k in ("source_id", "lang", "status", "reason",
                                  "prompts_version", "summary_screening", "summary_meta", "article_meta")}
        rows.append(dict(row, summary=brief["normalized"], article=answer["normalized"]))
    index = {x["source_id"]: x for x in rows}
    check(len(index) == len(group) == 62 and all(x["status"] == "ok" for x in rows), "Incomplete recovery")
    progress("generation", len(rows), len(rows), attempts_started=0, inherited=len(rows))
    return [index[d["source_id"]] for d in group]


def freeze(root):
    from generation.protocol import settings
    from pipeline.iteration import sources_from
    from research_protocol.panel import put
    from research_protocol.replication import seal
    manifest, selected, _, lineage = panel(root, settings({}))
    directory = root / "datasets" / RUN
    for d in selected:
        put(directory / d["path"], d["text"].encode())
    seal(directory / "manifest.json", manifest)
    seal(root / "checks" / RUN / "p85.json", lineage)
    check(sources_from(directory) == (manifest, selected), "Frozen inputs differ")
    print("Verified 260 P85 assignments, 259 requests, 257 stop. Offline 31 EN and 31 RU.")


def configure(dst):
    from research_protocol.materialize import edit, fast_dictionary, plain
    plain(dst, "plain-low", inherit=False)
    fast_dictionary(dst)
    gen = dst / "generation"
    defaults = gen / "defaults.json"
    save(defaults, dict(read(defaults), article_sampling={"top_p": 0.85}))
    body = '        body["max_completion_tokens"] = config["article_max_completion_tokens"]'
    edit(gen / "protocol.py", body, '        body.update(config["article_sampling"])\n' + body)
    path = dst / "prompts/pair.json"
    save(path, dict(read(path), id="scidat-" + RUN, hypothesis="Frozen P85 English extension.",
                    delta="Recover existing top_p=0.85 author replies. V2 RU is an auxiliary control."))
    shutil.copyfile(Path(__file__), gen / "study_extend17.py")
    shutil.copyfile(Path(__file__).with_name("cross17_generation.py"), gen / "study_cross17.py")
    it = dst / "pipeline/iteration.py"
    edit(it, "from generation.runner import generate",
         "from generation.study_extend17 import generate\nfrom generation.study_cross17 import previous as cached")
    edit(it, "generation=not variant,", "generation=False,")
    edit(it, "guard = nullcontext() if args.synthetic else production_lock()",
         "guard = nullcontext()  # No transport in this frozen-only adapter.")
    edit(it, "synthetic=args.synthetic, previous=parent)",
         "synthetic=args.synthetic, previous=cached(result, parent, args.synthetic))")


def prepare(root):
    from research_protocol.materialize import ROOT
    from research_protocol.replay_build import git
    from research_protocol.replication import seal
    dst = root / "code" / RUN
    check(not dst.exists() and not git(ROOT, "status", "--porcelain", "--untracked-files=no"),
          "Fresh isolated target and clean source required")
    ref = git(ROOT, "rev-parse", "HEAD")
    git(ROOT, "clone", "-q", "--local", str(ROOT), str(dst))
    check(git(dst, "rev-parse", "HEAD") == ref, "Checkout drift")
    configure(dst)
    env = dict(os.environ, PYTHONPATH=str(dst))
    owner = git(ROOT, "show", "-s", "--format=%an%x00%ae", ref).split("\0")
    for role in ("AUTHOR", "COMMITTER"):
        env["GIT_" + role + "_NAME"], env["GIT_" + role + "_EMAIL"] = owner
    git(dst, "add", "--", "generation", "pipeline/iteration.py", "transforms/dictionaries.py", "prompts/pair.json")
    git(dst, "commit", "-qm", "Materialize frozen " + RUN + " from " + ref, env=env)
    (dst / ".runtime").symlink_to((root / "release-validation/.runtime").resolve(strict=True))
    subprocess.run([sys.executable, "-B", "-m", "research_protocol.extend17_p85", str(root), "--freeze"],
                   cwd=dst, check=True, env=env)
    seal(root / "checks" / (RUN + "-code.json"),
         dict(source=ref, run_id=RUN, git_head=git(dst, "rev-parse", "HEAD"),
              pair=filehash(dst / "prompts/pair.json"), profile=filehash(dst / "profiles/final.json"),
              panel=filehash(root / "datasets" / RUN / "manifest.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    (freeze if args.freeze else prepare)(args.root.resolve(strict=True))
