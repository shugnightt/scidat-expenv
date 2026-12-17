"""Cumulative whole-document results from verified overnight releases.

Each block is an immutable run. Rebuild membership before the within-block
language balance and balance the combined roster exactly once. No external
texts, resampling, acceptance decisions or model calls are involved.
"""
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import zipfile

from pipeline.analysis import balance
from pipeline.archive import MANIFEST
from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from pipeline.segment_source import check_receipt, unique_sources
from research_protocol.assessment import ensure, reconcile_full, statistics
from research_protocol.independent_primary import same, scalar

RU_REFERENCE = (0.24461262414159235, 0.025260164208567026, 0.4717610534979385)
FIELDS = ("kl_tts", "delta", "kl_shuffle")
SIDES = ("human", "generated")


def _block(root, name):
    """Read the lossless per-document CSV, avoiding the large window arrays."""
    lab = root / "lab"
    run = lab / "runs" / identifier(name)
    receipt = read(run / "receipt.json")
    check_receipt(receipt, name)
    archive = lab / "exports" / (name + ".zip")
    ensure(read(archive.with_suffix(".receipt.json")) == receipt and
           archive.stat().st_size == receipt["size"] and filehash(archive) == receipt["sha256"],
           "Archive or receipt changed: " + name)
    # The receipt binds every ZIP byte. Check each local table used against
    # the corresponding hash inside that ZIP, without unpacking it again.
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read(MANIFEST))
    files = {f["path"]: f for f in manifest["files"]}
    ensure(manifest["run_id"] == name and manifest["schema_version"] == 1 and
           len(files) == len(manifest["files"]), "Bad archive manifest")

    def get(path):
        data = (run / "result" / path).read_bytes()
        ensure(len(data) == files[path]["size"] and hexdigest(data) == files[path]["sha256"],
               "Released file changed: " + name + "/" + path)
        return data

    def table(path):
        return csv.DictReader(io.StringIO(get(path).decode("utf-8-sig"), newline=""))

    conditions = json.loads(get("conditions.json"))
    inputs = json.loads(get("input/manifest.json"))
    cfg = conditions["settings"]["analysis"]
    ensure(conditions["run_id"] == name and conditions["synthetic"] is False
           and conditions["dataset_manifest_sha256"] == hexdigest(canonical(inputs))
           and (cfg["bins"], cfg["pseudocount"], cfg["shuffle_epsilon"]) == (12, .5, 1e-10),
           "Wrong release or analysis profile")
    method = json.loads(get("measurement-checkpoints/method.json"))
    signature = hexdigest(canonical(method))
    ensure(method["mode"] == "live" and method["settings"] == conditions["settings"]["measurement"]
           and method["transformations"] == conditions["settings"]["transforms"],
           "Measurement profile changed")
    cohort = unique_sources(json.loads(get("cohort.json")))
    members = unique_sources(table("tables/memberships.csv"))
    sources = unique_sources(inputs["documents"])
    ensure(sources and sources.keys() == members.keys() == cohort.keys(), "Different assignments")
    docs = {}
    for row in table("tables/documents.csv"):
        key = row["source_id"], row["origin"]
        ensure(key not in docs and key[1] in SIDES and row["measurement_signature"] == signature,
               "Duplicate observation, unknown origin or changed method")
        docs[key] = row

    parents, rows = [], {}
    for sid, source in sources.items():
        m, c = members[sid], cohort[sid]
        lang, sha, group = source["lang"], source["sha256"], source["duplicate_group"]
        rank = hexdigest(("scidat.balance.v1:42:" + sid).encode())
        ensure(m["lang"] == c["lang"] == lang and lang in ("ru", "en") and group
               and m["rank_sha256"] == rank and m["source_sha256"] == c["source_sha256"] == sha
               and files["input/" + source["path"]]["sha256"] == sha
               and int(m["quintile"]) == source["quintile"] in range(1, 6),
               "Parent identity or input stratum changed")
        measured = c["status"] == "ok"
        valid = measured and m["human_status"] == m["generated_status"] == "ok"
        if measured:
            ensure(c["article_sha256"] == m["article_sha256"] == files[c["article_path"]]["sha256"],
                   "Article identity changed")
            for side, field in zip(SIDES, ("source_sha256", "article_sha256")):
                d = docs.pop((sid, side))
                ensure(d["text_sha256"] == c[field] and d["lang"] == lang
                       and d["status"] == m[side + "_status"] and d["pair_status"] == m["status"],
                       "Measurement identity changed")
                if valid:
                    vals = {k: float(d[k]) for k in ("tts", "perturbation", "shuffle")}
                    ensure(all(map(math.isfinite, vals.values())) and vals["tts"] > 0
                           and 0 <= vals["perturbation"] <= 2 and 0 <= vals["shuffle"] <= 2
                           and int(d["n_windows"]) == int(d["valid_windows"]) > 0,
                           "Incomplete primary observation")
                    rows[sid, side] = dict(source_id=sid, pair_id=sid, lang=lang, origin=side,
                                           tokens=int(d["n_tokens"]), **vals)
        ensure(valid or (m["status"] == "excluded" and m["reason"]), "Missing exclusion")
        parents.append(dict(source_id=sid, lang=lang, sha256=sha, duplicate_group=group,
                            article_sha256=c.get("article_sha256"), quintile=source["quintile"],
                            rank_sha256=rank, status="ok" if valid else "excluded",
                            reason=None if valid else m["reason"]))
    ensure(not docs, "Unassigned observations")
    previous = [dict(p) for p in parents]
    balance(previous)
    ensure(all((p["status"], p["reason"] or "") ==
               (members[p["source_id"]]["status"], members[p["source_id"]]["reason"])
               for p in previous), "Cannot reproduce local membership")
    refs = {r["scope"]: r for r in json.loads(get("tables/summary.json"))}
    return parents, rows, previous, refs, signature, receipt["sha256"]


def _evaluate(parents, rows, refs=None):
    selected = sorted(p["source_id"] for p in parents if p["status"] == "ok")
    data = [rows[sid, side] for sid in selected for side in SIDES]
    points = {}
    for scope in ("ru", "en", "all"):
        block = data if scope == "all" else [r for r in data if r["lang"] == scope]
        n = len(block) // 2
        score = statistics(block)
        ensure(score["n"] == score["valid_tts"] == score["valid_delta"] ==
               score["valid_shuffle"] == [score["n_index"]] * 2 == [n, n],
               "Partial measurement coverage")
        if refs is not None:
            reconcile_full(score, refs[scope.upper()])
        if n < 2:
            ensure(refs is not None, "Insufficient combined support")
            continue
        ensure(all(score[k] is not None and math.isfinite(score[k]) for k in FIELDS),
               "Undefined primary outcome")
        if refs is not None:
            # Independent scalar implementation of both directed KLs, the
            # log ratio of means and all 128 orders on this actual release.
            independent = scalar(block)
            ensure(all(same(score[k], independent[k]) for k in FIELDS),
                   "Independent block calculation disagrees")
        points[scope] = [n, *(score[k] for k in FIELDS)]
    return points


def _external(root, scores):
    path = root / "assessment/v22-exact-wins17-v1/counts.json"
    benchmark = read(path)
    names, thresholds = benchmark["names"], benchmark["thresholds"]
    ensure(len(names) == len(set(names)) == len(thresholds) == 13 and
           all(len(t) == 3 and all(math.isfinite(x) and x > 0 for x in t) for t in thresholds),
           "Invalid English reference table")

    def better(lang, target):
        return all(abs(x) < y for x, y in zip(scores[lang][1:], target, strict=True))

    wins = [better("en", t) for t in thresholds]
    wins.insert(3, better("ru", RU_REFERENCE))
    labels = [*names[:3], "MGT-1 Multi", *names[3:]]
    return dict(passed=[label for label, won in zip(labels, wins) if won],
                main_wins=sum(wins[:6]), wins=sum(wins), main_total=6, total=14,
                external_sha256=hexdigest(canonical([names, thresholds, RU_REFERENCE])))


def score(root: Path, names: list[str], out: Path):
    """Write one small, immutable JSON summary per cumulative prefix."""
    root, out = Path(root), Path(out)
    ensure(names and len(names) == len(set(names)), "Need distinct completed runs")
    parents, rows, blocks, methods = [], {}, {}, set()
    for i, name in enumerate(names):
        people, observations, official, refs, method, sha = _block(root, name)
        methods.add(method)
        ensure(len(methods) == 1, "Different measurement signatures")
        # First invocation verifies the first block. Each subsequent prefix
        # validates its new block against the release before combining.
        if i == len(names) - 1:
            block_scores = _evaluate(official, observations, refs)
        blocks[name] = dict(archive_sha256=sha, assigned=len(people),
                            official=refs["ALL"]["n_pairs"])
        parents.extend(people)
        rows.update(observations)
    for field in ("source_id", "duplicate_group", "sha256"):
        ensure(len({p[field] for p in parents}) == len(parents), "Repeated source: " + field)
    balance(parents)
    result = _evaluate(parents, rows) if len(names) > 1 else block_scores
    ensure("ru" in result and "en" in result and
           result["all"][0] == 2 * result["ru"][0] == 2 * result["en"][0],
           "Missing or unbalanced language support")
    ids = sorted((p["source_id"], p["sha256"], p["article_sha256"]) for p in parents
                 if p["status"] == "ok")
    result.update(n_per_language=result["ru"][0], assigned=len(parents),
                  excluded=len(parents) - len(ids),
                  exclusions=dict(Counter(p["reason"] for p in parents if p["status"] != "ok")),
                  repeated_articles=len(ids) - len({d[-1] for d in ids}),
                  roster_sha256=hexdigest(canonical(ids)), blocks=blocks,
                  measurement_signature=methods.pop(), code_sha256=filehash(Path(__file__)),
                  columns=["n_pairs", *FIELDS], **_external(root, result))
    with lock(out.with_suffix(out.suffix + ".lock")):
        if out.exists():
            ensure(read(out) == result, "Existing summary has a different plan or result")
        else:
            save(out, result)
    return result
