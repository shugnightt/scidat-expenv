"""Offline-only generation adapter for a verified subset of V2, never a new model call."""
from pathlib import Path
import os

from generation.protocol import settings
from generation.records import read_record
from generation.verify_v2 import verify
from pipeline.io import filehash, hexdigest, read, save, write_bytes


def generate(sources, output_dir, config, *, progress, synthetic=False):
    if synthetic or config != settings({}):
        raise ValueError("Frozen V2 requires the original real request settings")
    base = Path(os.environ["SCIDAT_FROZEN_RESULT"]).resolve(strict=True)
    metadata = verify(base)
    inventory = {f["path"]: f for f in read(base.parent / "archive-manifest.json")["files"]}
    receipt = read(base.parent / "receipt.json")
    if receipt["run_id"] != "iter002-science400-v2" or receipt["boundary"] != "verified_archive_ready":
        raise ValueError("Wrong frozen parent")
    cohort = {d["source_id"]: d for d in read(base / "cohort.json")}
    snapshot = read_record(base / "generation/snapshot.json")
    inherited = dict(mode="frozen_subset", live_requests=0, parent=receipt["run_id"],
                     parent_archive_sha256=receipt["sha256"], original_protocol=metadata,
                     original_inventory_size=len(snapshot["sources"]), included=[])
    rows = []

    def carry(p):
        key = p.relative_to(base).as_posix()
        if filehash(p) != inventory[key]["sha256"]:
            raise ValueError("Original record changed")
        target = output_dir / p.relative_to(base / "generation")
        if not target.exists():
            write_bytes(target, p.read_bytes())
        if filehash(target) != inventory[key]["sha256"]:
            raise ValueError("Frozen inheritance mismatch")

    # The original snapshot must retain the original inventory for stage signatures.
    carry(base / 'generation/snapshot.json')
    for s in sources:
        sid = s["source_id"]
        old = cohort[sid]
        if (old["status"] != "ok" or old["lang"] != s["lang"]
                or old["source_sha256"] != hexdigest(s["text"].encode())):
            raise ValueError(f"Different or incomplete frozen source {sid}")
        row = dict(source_id=sid, lang=s["lang"], status="ok", reason=None,
                   prompts_version=snapshot["pair"]["id"], summary_screening=old.get("summary_screening"))
        directory = base / "generation/documents" / hexdigest(sid.encode())
        for stage in ("summary", "article"):
            folder = directory / stage
            carry(folder / "request.json")
            files = sorted(folder.glob("attempt-*.json"))
            for p in files:
                carry(p)
            response = read_record(files[-1])["response"]
            row[stage] = response["normalized"]
            row[stage + "_meta"] = response["meta"]
            if (" ".join(response["raw"].split()) != row[stage] or response["meta"] != old[stage + "_meta"]
                    or response["meta"]["finish_reason"] != "stop"):
                raise ValueError("Different normalized text, metadata or stop reason")
        if hexdigest(row["article"].encode()) != old["article_sha256"]:
            raise ValueError("Different frozen output")
        inherited["included"].append({k: old[k] for k in ("source_id", "source_sha256", "article_sha256")})
        rows.append(row)
        progress("generation", len(rows), len(sources), attempts_started=0, inherited=len(rows))
    lineage = output_dir.parent / "provenance/inheritance.json"
    if lineage.exists() and read(lineage) != inherited:
        raise ValueError("Different frozen provenance")
    save(lineage, inherited)
    return rows
