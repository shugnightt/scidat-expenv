"""Private mixed checkout. RU is frozen V2. Only EN reaches the live runner."""
import os
from pathlib import Path

from generation.records import digest, read_record
from generation.runner import generate as live
from pipeline.io import filehash, hexdigest, read, save, write_bytes
from pipeline.segment_source import documents, open_parent

CONTROL = "iter002-control260-v1"


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def archive_root():
    return Path(os.environ["SCIDAT_PARENT_WORKSPACE"]).resolve(strict=True)


def frozen_ru(sources, folder):
    """Archive both original stages separately from the fresh EN snapshot."""
    with open_parent(archive_root() / "exports" / (CONTROL + ".zip")) as parent:
        check(parent.run_id == CONTROL and not parent.conditions["synthetic"], "Wrong V2 parent")
        roster = {r["source_id"] for r in documents(parent) if r["lang"] == "ru"}
        cohort = {d["source_id"]: d for d in parent.json("cohort.json")}
        origin = parent.json("provenance/inheritance.json")
        check(origin["parent"] == "iter002-science400-v2" and not origin["live_requests"], "V2 lineage")

        def carry(name):
            dest = folder / name
            if not dest.exists():
                write_bytes(dest, parent.bytes(name))
            check(filehash(dest) == parent.files[name]["sha256"], "Frozen bytes changed")
            return read_record(dest)

        snap = carry("generation/snapshot.json")
        rows, included = [], []
        for source in sources:
            sid = source["source_id"]
            old = cohort[sid]
            check(sid in roster and source["lang"] == old["lang"] == "ru"
                  and hexdigest(source["text"].encode()) == old["source_sha256"]
                  and source["duplicate_group"] == old["duplicate_group"], "Wrong frozen source")
            row = {k: old[k] for k in ("source_id", "lang", "status", "reason",
                                       "prompts_version", "summary_screening")}
            for stage in ("summary", "article"):
                prefix = "generation/documents/" + hexdigest(sid.encode()) + "/" + stage + "/"
                req = carry(prefix + "request.json")
                fingerprint = digest(dict(snapshot_sha256=digest(snap), source_id=sid, stage=stage,
                                          request_sha256=digest(req["payload"])))
                check(req["stage_sha256"] == fingerprint and req["source_id"] == sid
                      and req["stage"] == stage, "Frozen request identity")
                trials = sorted(k for k in parent.files if k.startswith(prefix + "attempt-"))
                check(trials, "Missing V2 attempt")
                for i, key in enumerate(trials, 1):
                    last = carry(key)
                    check(last["stage_sha256"] == fingerprint and last["attempt"] == i and
                          (last["state"] == "succeeded") == (i == len(trials)), "Frozen attempt")
                response = last["response"]
                check(response["meta"] == old[stage + "_meta"] and
                      " ".join(response["raw"].split()) == response["normalized"], "V2 response")
                row[stage], row[stage + "_meta"] = response["normalized"], response["meta"]
            check(row["article"].encode() == parent.bytes(old["article_path"]), "V2 text mismatch")
            rows.append(row)
            included.append({k: old[k] for k in ("source_id", "source_sha256", "article_sha256")})
        save(folder / "lineage.json", dict(parent=parent.lineage, original=origin["parent"],
                                            original_sha256=origin["parent_archive_sha256"],
                                            included=included, live_requests=0))
        return rows


def generate(sources, output_dir, config, *, progress, synthetic=False):
    ru, en = [[s for s in sources if s["lang"] == lang] for lang in ("ru", "en")]
    check(not synthetic and len(ru) == len(en) == 50 and len(sources) == 100, "Need real 50+50")
    check(config["concurrency"] == 20 and config["reasoning_effort"] == "low"
          and config["article_max_completion_tokens"] == 32768, "Wrong EN generation settings")
    frozen = frozen_ru(ru, output_dir.parent / "provenance" / "ru-v2")
    fresh = live(en, output_dir, config, progress=progress)
    rows = {r["source_id"]: r for r in frozen + fresh}
    check(len(rows) == 100, "Incomplete generation roster")
    return [rows[s["source_id"]] for s in sources]


def previous(result, parent, synthetic):
    if synthetic or parent is not None:
        return parent
    work = archive_root()
    base = work / "runs" / CONTROL / "result"
    with open_parent(work / "exports" / (CONTROL + ".zip")) as ref:
        check(ref.lineage == read(result / "provenance/ru-v2/lineage.json")["parent"], "Parent changed")
        for name, row in ref.files.items():
            if name.startswith(("measurement-checkpoints/", "sentence-boundaries/", "transformations/")):
                check(filehash(base / name) == row["sha256"], "Damaged measurement cache")
    # Standard per-document keys also require text hash and measurement dependencies.
    return base
