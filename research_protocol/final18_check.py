"""Separate full-text delivery check for the four untouched blocks and incomplete history."""
from collections import Counter
import os
from pathlib import Path
from generation.records import digest, read_record
from pipeline.io import filehash, read, save, hexdigest
from pipeline.iteration import sources_from
from . import final18_archive as audit, final18_quality as q
from .night18_panels import BLOCKS
from .night18_build import require
from .night18_quality import render_en as old_en


def reconstruct(base, doc):
    """Unreleased runs may still contain accepted responses. Never invent a cohort."""
    sid = doc["source_id"]
    def last(stage):
        prefix = base / "generation/documents" / hexdigest(sid.encode()) / stage
        trials = [read_record(f) for f in sorted(prefix.glob("attempt-*.json"))]
        accepted = [x for x in trials if x["state"] == "succeeded"]
        if not accepted:
            return None
        require(accepted == [trials[-1]], "Unexpected attempts after accepted answer")
        return accepted[0]["response"]
    answer = last("article")
    if answer is None:
        return None
    if doc["lang"] == "ru":
        return last("opening")["normalized"]+" "+answer["normalized"]
    return old_en(answer)


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    records, used = [], set()
    for name in BLOCKS[6:10]:
        base = root / "lab/runs" / name / "result"
        _, docs = sources_from(base / "input")
        roster = ({x["source_id"]:x for x in read(base/"cohort.json")}
                  if (base/"cohort.json").is_file() else None)
        require(len(docs) == 100 and (roster is None or len(roster)==100), "Incomplete assignment")
        for d in docs:
            sid = d["source_id"]
            require(sid not in used, "Input changed")
            used.add(sid)
            body = reconstruct(base,d)
            obs = audit.inspect(base,d,body)
            if roster is not None:
                z = roster.pop(sid)
                require(d["sha256"] == z["source_sha256"] and obs["g"] == z["article_sha256"], "Article drift")
            if not body:
                records.append(dict(obs, run=name, released=False))
                continue
            art = next(j for j in obs["journal"] if j["stage"]=="article" and j["state"]=="succeeded")
            if d["lang"]=="en" and art["candidate"]=="ok":
                obs["discrepancy"] = art["rendered"] != obs["g"]
                if obs["discrepancy"]:
                    print("review", name, sid, flush=True)
            records.append(dict(obs, run=name, released=roster is not None))
        print("checked", name, flush=True)
    audit.compact(records)
    save(out/"deliveries.json", dict(rows=records, policy=filehash(Path(q.__file__))))
    print("verified",len(records), digest(records),flush=True)


if __name__ == "__main__":
    run(Path(os.environ["R"]), Path(os.environ["F"])/"heldout-v1")
