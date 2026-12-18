"""Separate full-text delivery check for the four untouched blocks and incomplete history."""
from collections import Counter
import os
from pathlib import Path
from generation.records import digest, read_record
from pipeline.io import filehash, read, save
from pipeline.iteration import sources_from
from . import final18_archive as audit, final18_quality as q
from .night18_panels import BLOCKS
from .night18_build import require


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    records, used = [], set()
    for name in BLOCKS[6:10]:
        base = root / "lab/runs" / name / "result"
        _, docs = sources_from(base / "input")
        roster = {x["source_id"]:x for x in read(base/"cohort.json")}
        require(len(roster) == len(docs) == 100, "Incomplete delivery")
        for d in docs:
            sid = d["source_id"]
            z = roster.pop(sid)
            require(sid not in used and d["sha256"] == z["source_sha256"], "Input changed")
            used.add(sid)
            body = (base / z["article_path"]).read_text(encoding="utf-8")
            obs = audit.inspect(base,d,body)
            require(obs["g"] == z["article_sha256"], "Article drift")
            art = next(j for j in obs["journal"] if j["stage"]=="article" and j["state"]=="succeeded")
            if d["lang"]=="en" and art["candidate"]=="ok":
                obs["discrepancy"] = art["rendered"] != obs["g"]
                if obs["discrepancy"]:
                    print("review", name, sid, flush=True)
            records.append(dict(obs, run=name))
        print("checked", name, flush=True)
    audit.compact(records)
    save(out/"deliveries.json", dict(rows=records, policy=filehash(Path(q.__file__))))
    print("verified",len(records), digest(records),flush=True)


if __name__ == "__main__":
    run(Path(os.environ["R"]), Path(os.environ["F"])/"heldout-v1")
