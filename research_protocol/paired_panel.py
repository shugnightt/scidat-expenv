"""Bind two study arms to the same parent IDs, stop reasons and fixed held-out roles."""
from collections import Counter
import os
from pathlib import Path
import sys

from generation.records import digest, read_record
from pipeline.analysis import balance, length_strata
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.segment_source import documents, open_parent
from research_reproduction.benchmark import _observations
from research_reproduction.sampling import checked_manifest
from .compare_registry import TRACKS
from .panel import ensure, normalized, PARENT
from .render import messages_for
from .replication import STUDY, CONTROL, FRESH, PILOT, REFERENCE, prepare, seal
from .writing import stage_info

ARMS = {"v2": (REFERENCE, CONTROL), "v38": (PILOT, FRESH)}
ROLES = ("train", "validation", "internal_test")
NAME = "paired-transfer-260-v1"
PRIMARY = ("llmtrace-ru", "llmtrace-en")


def registry(root):
    base = root / "external/runs"
    out = {}
    seen = set()
    for part in ("a", "b"):
        for path in sorted((base / f"registered-official-{part}-v1/datasets").glob("*/manifest.json")):
            slug = path.parent.name
            obj = checked_manifest(path.parent)
            ensure(slug not in out and slug == obj["dataset"] and obj["seed"] == 42
                   and obj["status"] == "prepared" and obj["per_class"] == 500, "External registration")
            texts = {d["text_sha256"] for d in obj["documents"]}
            ensure(len(texts) == 1000, "Intra-test duplicate")
            out[slug] = dict(sample=obj["manifest_sha256"], folder=str(path.parent.relative_to(base)),
                             shared_with_earlier=len(texts & seen))
            seen.update(texts)
    ensure(set(out) == set(TRACKS), "Wrong registered test set")
    return out


def external(root, slug, info):
    folder = root / "external/runs" / info["folder"]
    release = checked_manifest(folder)
    ensure(release["manifest_sha256"] == info["sample"] and release["dataset"] == slug, "Changed test")
    rows = []
    for doc, sample in zip(release["documents"], _observations(folder, release), strict=True):
        ensure(doc["split"] == "test" and doc["label"] in ("human", "machine"), "Wrong split")
        topic = doc.get("topic_id")
        ensure((topic is not None) == (slug in PRIMARY), "External topic coverage changed")
        rows.append(dict(source_id=sample["source_id"], lang=sample["lang"], text=sample["text"],
                         group=sample["source_id"] if topic is None else str(topic),
                         label=int(doc["label"] == "machine"), sha=doc["text_sha256"]))
    ensure(Counter(r["label"] for r in rows) == {0:500, 1:500} and
           len({r["source_id"] for r in rows}) == 1000, "Invalid external test")
    return rows


def verify_wire(base, snap, doc, human, generated):
    sid = doc["source_id"]
    cfg = snap["config"]
    first = None
    for stage in ("summary", "article"):
        submission, reply = stage_info(base, sid, stage)
        payload = submission["payload"]
        messages = messages_for(snap["pair"][stage], stage, dict(text=human, lang=doc["lang"]), first)
        expect = dict(model=cfg["model"], messages=messages, stream=True, stream_options={"include_usage": True},
                      reasoning_effort="low", chat_template_kwargs={"thinking": True})
        for key in ("seed", "temperature", "top_p"):
            if cfg[key] is not None:
                expect[key] = cfg[key]
        if stage == "article":
            expect["max_completion_tokens"] = 65536
        ensure(payload == expect and reply["meta"] == doc[stage + "_meta"] and
               reply["meta"]["finish_reason"] == "stop", "Unexpected writer or source request")
        # Inherited intermediate records keep their own bound snapshot. New records bind to this run.
        if stage == "article" or base.parent.name == FRESH:
            expected = digest(dict(snapshot_sha256=digest(snap), source_id=sid, stage=stage,
                                   request_sha256=digest(payload)))
            ensure(submission["stage_sha256"] == expected, "Wrong request signature")
            folder = base / "generation/documents" / hexdigest(sid.encode()) / stage
            trials = [read_record(f) for f in sorted(folder.glob("attempt-*.json"))]
            ensure(all(a["stage_sha256"] == expected and a["attempt"] == i and
                       a["state"] == ("succeeded" if i == len(trials) else "failed")
                       for i, a in enumerate(trials, 1)), "Selection or retry after success")
        first = reply["normalized"]
    ensure(first == generated, "Changed answer")


def arm_sources(root, name, plan, frozen, check_archives=False):
    base = root / "lab/runs" / name / "result"
    pilot = name in (REFERENCE, PILOT)
    active = name in (PILOT, FRESH)
    expected = {i:r for i,r in plan["roles"].items() if (r["arm"] == "development") == pilot}
    paths = ("input/manifest.json", "generation/snapshot.json", "cohort.json", "conditions.json")
    hashes = {p:filehash(base/p) for p in paths}
    ensure(hashes[paths[0]] == plan["pilot_sha256" if pilot else "manifest_sha256"], "Plan drift")
    inputs = read(base/paths[0])
    snap = read_record(base/paths[1])
    cond = read(base/paths[3])
    ensure(not cond["synthetic"] and not snap["synthetic"] and cond["run_id"] == name, "Non-live arm")
    if active:
        prior = read_record(root / "lab/runs" / PILOT / "result/generation/snapshot.json")
        ensure(snap["config"] == prior["config"] == cond["settings"]["generation"] and
               all(snap["pair"][k] == prior["pair"][k] for k in ("summary", "article", "mode", "delivery")),
               "Changed generation method")
    docs = read(base/paths[2])
    by_id = {d["source_id"]:d for d in docs}
    ensure(len(by_id) == len(docs) and set(by_id) == set(expected), "Wrong IDs")
    strata, _ = length_strata(by_id, inputs)
    proposed, rows = [], {}
    for sid, d in by_id.items():
        spec = expected[sid]
        ensure(d["source_sha256"] == spec["sha256"] and d["lang"] == spec["lang"]
               and strata[sid] == spec["quintile"], "Source identity changed")
        proposed.append(dict(source_id=sid, lang=d["lang"], status=d["status"], quintile=strata[sid],
                             rank_sha256=hexdigest(("scidat.balance.v1:42:" + sid).encode())))
        if d["status"] != "ok":
            ensure(d["status"] == "excluded" and d["reason"], "Unresolved source")
            continue
        pair = []
        for label, item in enumerate(("source", "article")):
            text = base.joinpath(*safe_parts(d[item + "_path"])).read_text(encoding="utf-8")
            sha = hexdigest(text.encode())
            ensure(sha == d[item + "_sha256"] and len(text) == d["generated_chars" if label else "source_chars"],
                   "Changed text")
            pair.append(dict(source_id=sid, lang=d["lang"], label=label, group=spec["duplicate_group"],
                             text=text, sha=sha, quintile=spec["quintile"]))
        ensure(all(d[key]["finish_reason"] == "stop" and d[key]["status"] == "complete"
                   for key in ("summary_meta","article_meta")), "Incomplete reply")
        if active:
            verify_wire(base, snap, d, pair[0]["text"], pair[1]["text"])
        else:
            ensure(frozen[sid]["article_sha256"] == pair[1]["sha"] and
                   frozen[sid]["source_sha256"] == pair[0]["sha"], "Changed V2 pair")
        rows[sid] = pair
    balance(proposed)
    eligible = {x["source_id"] for x in proposed if x["status"] == "ok"}
    lineage = None
    # A transport success can still fail measurement (e.g. too few tokens).
    # The development archives are already final before any new fit.
    # Use their actual post-measurement inclusion and balance on every call.
    if pilot or check_archives:
        with open_parent(root / "lab/exports" / (name+".zip")) as parent:
            ensure(parent.run_id == name and not parent.conditions["synthetic"] and
                   all(parent.files[p]["sha256"] == sha for p,sha in hashes.items()), "Archive input drift")
            final = documents(parent)
            approved = {(d["source_id"],int(d["origin"]=="generated")):d["article_sha256"] for d in final}
            ensure(len(approved) == len(final) and final, "Missing or duplicated measurements")
            if pilot:
                eligible = {i for i, label in approved if label == 0}
                ensure(eligible.issubset(rows), "Archive selected a failed response")
                hashes["tables/memberships.csv"] = parent.files["tables/memberships.csv"]["sha256"]
            ensure(approved == {(i,r["label"]):r["sha"] for i in eligible for r in rows[i]},
                   "Archive eligibility differs. Discard provisional weights and re-register.")
            lineage = parent.lineage
    return {i:rows[i] for i in eligible}, dict(hashes=hashes, dropped=sorted(set(expected)-eligible)), lineage


def panel(root, check_archives=False):
    prepare(root)
    plan_path = root / "checks" / (STUDY+".json")
    plan = read(plan_path)
    frozen = {r["source_id"]:r for r in read(root / "vault" / PARENT / "result/cohort.json")}
    records, hashes, archives = {}, {}, {}
    for arm, runs in ARMS.items():
        all_pairs = records[arm] = {}
        for name in runs:
            rows, hashes[name], archives[name] = arm_sources(root, name, plan, frozen, check_archives)
            ensure(not set(all_pairs).intersection(rows), "Pilot overlap")
            all_pairs.update(rows)
    common = sorted(set.intersection(*(set(values) for values in records.values())))
    roles = plan["roles"]
    by_role = {k:[i for i in common if roles[i]["role"] == k] for k in ROLES}
    ensure(all(by_role.values()) and len({roles[i]["duplicate_group"] for i in common}) == len(common)
           and all(records["v2"][i][0] == records["v38"][i][0] for i in common), "Split or H mismatch")
    result, norms = {}, set()
    for arm, values in records.items():
        result[arm] = {k:[r for i in ids for r in values[i]] for k,ids in by_role.items()}
        for sid in common:
            for r in values[sid]:
                if arm == "v38" and not r["label"]:
                    continue
                key = normalized(r["text"])
                ensure(key not in norms, "Within-study text duplication")
                norms.add(key)
    tests = registry(root)
    out = root/NAME
    for slug, spec in tests.items():
        test = external(root, slug, spec)
        ensure(not norms.intersection(normalized(r["text"]) for r in test), "Normalized external overlap")
    counts = {k:dict(Counter(roles[i]["lang"] for i in ids)) for k,ids in by_role.items()}
    registration = dict(source_plan=filehash(plan_path), inputs=hashes, counts=counts, roles=by_role,
                        external=tests, seeds=plan["model_seeds"], code=filehash(Path(__file__)))
    seal(out/"split.json",registration)
    if check_archives:
        seal(out/"archive-check.json",dict(split=filehash(out/"split.json"), archives=archives))
    print("checked panel", counts, "archives", check_archives, "tests",len(tests),flush=True)
    return result,registration


if __name__ == "__main__":
    os.umask(0o077)
    root = Path(sys.argv[1]).resolve(strict=True)
    with lock(root/"checks/paired-panel.lock"):
        panel(root, sys.argv[2:] == ["--archives"])
