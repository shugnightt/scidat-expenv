"""Verify the frozen V2 pair, both document identities and the archived wire payloads."""
import argparse
from collections import Counter
from pathlib import Path

from pipeline.io import filehash, hexdigest, read, safe_parts
from .protocol import PAIR_PATH, request, settings
from .records import digest, read_record

PAIR_SHA256 = "9c19a77f121d241f67a6360222ae0bd5a1bd7d0d44fb955cc807546c69d909af"
CONFIG_SHA256 = "6f1a07b5a9e91fd1bacb3a939a855e8094898dadef17cd8707f310967813efad"


def verify(result):
    snapshot = read_record(result / "generation/snapshot.json")
    pair = read(PAIR_PATH)
    if pair != snapshot["pair"] or digest(pair) != snapshot["pair_sha256"] or digest(pair) != PAIR_SHA256:
        raise ValueError("Archived and installed V2 prompt pairs differ")
    if (snapshot["synthetic"] is not False or digest(snapshot["config"]) != CONFIG_SHA256
            or snapshot["config"] != settings({})):
        raise ValueError("Archived or installed V2 generation settings differ from the verified service profile")
    manifest = read(result / "input/manifest.json")
    cohort = {item["source_id"]: item for item in read(result / "cohort.json")}
    inventory = {item["source_id"]: item for item in snapshot["sources"]}
    counts = Counter()
    for doc in manifest["documents"]:
        sid = doc["source_id"]
        row = cohort[sid]
        data = (result / "input").joinpath(*safe_parts(doc["path"])).read_bytes()
        if (hexdigest(data) != doc["sha256"] or doc["sha256"] != row["source_sha256"]
                or inventory[sid] != dict(source_id=sid, lang=doc["lang"], source_sha256=doc["sha256"])
                or doc["lang"] != row["lang"]):
            raise ValueError(f"Frozen source mismatch: {sid}")
        source = dict(source_id=sid, text=data.decode(), lang=doc["lang"])
        directory = result / "generation/documents" / hexdigest(sid.encode())
        summary = None
        for stage in ("summary", "article"):
            path = directory / stage / "request.json"
            if stage == "article" and not path.exists() and row["status"] == "excluded":
                continue
            rec = read_record(path)
            payload = request(snapshot["config"], pair[stage], stage, source, summary)
            if rec["source_id"] != sid or rec["stage"] != stage or rec["payload"] != payload:
                raise ValueError(f"Wire request mismatch: {sid}/{stage}")
            counts[stage] += 1
            attempt = read_record(sorted(path.parent.glob("attempt-*.json"))[-1])
            if attempt["state"] != "succeeded" or attempt["stage_sha256"] != rec["stage_sha256"]:
                raise ValueError(f"Invalid final attempt: {sid}/{stage}")
            response = attempt["response"]
            if row["status"] == "ok" and response["meta"]["finish_reason"] != "stop":
                raise ValueError(f"Incomplete admitted response: {sid}/{stage}")
            if stage == "summary":
                summary = response["normalized"]
            elif row["status"] == "ok":
                article = result.joinpath(*safe_parts(row["article_path"]))
                if hexdigest(response["normalized"].encode()) != row["article_sha256"] or filehash(article) != row["article_sha256"]:
                    raise ValueError(f"Frozen generation mismatch: {sid}")
                counts["completed_pairs"] += 1
    ids = {doc["source_id"] for doc in manifest["documents"]}
    if set(cohort) != ids or set(inventory) != ids or len(ids) != len(manifest["documents"]):
        raise ValueError("Frozen cohort differs from inventory")
    return {"pair_sha256": PAIR_SHA256, "config_sha256": CONFIG_SHA256,
            "snapshot_sha256": filehash(result / "generation/snapshot.json"), **counts}


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    print(json.dumps(verify(parser.parse_args().result), indent=2))
