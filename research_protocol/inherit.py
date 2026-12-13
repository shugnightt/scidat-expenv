"""Inherit only verified actual replies with exactly the same wire request."""
from functools import lru_cache
import os
from pathlib import Path

from generation.records import digest, read_record
from pipeline.io import filehash, hexdigest, read, save, write_bytes
from pipeline.segment_source import open_parent

STRICT = "iter034-commission60-v1"


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def identical_write(target, data):
    if target.exists():
        check(target.read_bytes() == data, "Conflicting inherited record")
    else:
        write_bytes(target, data)


@lru_cache(maxsize=1)
def inherit_index(out):
    root = Path(os.environ["SCIDAT_PARENT_WORKSPACE"])
    archive = root / "exports" / (STRICT + ".zip")
    original_root = root / "runs" / STRICT / "result"
    local = out.parent / 'provenance' / STRICT
    index = {}
    with open_parent(archive) as parent:
        check(parent.run_id == STRICT, "Wrong parent")
        conditions = read(out.parent / "conditions.json")
        cfg = conditions['settings']
        author = cfg['generation'].get("article_reasoning_effort")
        if author is not None:
            check(author in ('max', 'low'), "Invalid author effort")
        base_generation = {k: v for k, v in cfg["generation"].items() if k != 'article_reasoning_effort'}
        if author and base_generation['article_max_completion_tokens'] == 65536:
            check(base_generation['stream_deadline_seconds'] == 7200, "Invalid extended deadline")
            # Only the writer's budget is sent to the server. Inherited stage requests
            # must still compare byte-for-byte, including the absence of a client cap.
            base_generation.update(article_max_completion_tokens=32768, stream_deadline_seconds=3600)
        check(dict(cfg, generation=base_generation) == parent.conditions["settings"]
              and conditions["dataset_manifest_sha256"] == parent.conditions["dataset_manifest_sha256"]
              and not parent.conditions["synthetic"], "Parent config")
        current = read_record(out / "snapshot.json")
        name = "generation/snapshot.json"
        identical_write(local / name, parent.bytes(name))
        snap = read_record(local / name)
        check(current['pair']['summary'] == snap['pair']['summary']
              and current['pair']['article'] == snap['pair']['article']
              and current['config'] == cfg['generation'] and base_generation == snap['config']
              and current['sources'] == snap['sources'],
              "Prior templates, config or sources changed")
        for key, entry in parent.files.items():
            if key.startswith(('measurement-checkpoints/', 'transformations/', 'sentence-boundaries/')):
                check(filehash(original_root / key) == entry["sha256"], "Damaged measurement provenance")
            if key.startswith("generation/documents/") and (not author or "/summary/" in key):
                identical_write(local / key, parent.bytes(key))
        for source in snap["sources"]:
            sid = source["source_id"]
            folder = local / 'generation/documents' / hexdigest(sid.encode())
            for stage in ("summary", "article"):
                stage_dir = folder / stage
                if stage == "article" and (author or not stage_dir.exists()):
                    continue
                request = read_record(stage_dir / 'request.json')
                key = digest(dict(snapshot_sha256=digest(snap), source_id=sid, stage=stage,
                                  request_sha256=digest(request["payload"])))
                check(request["stage_sha256"] == key and request["source_id"] == sid
                      and request["stage"] == stage, "Parent stage identity")
                attempts = sorted(stage_dir.glob("attempt-*.json"))
                check(attempts, "No original attempts")
                for i, path in enumerate(attempts, 1):
                    last = read_record(path)
                    check(last["stage_sha256"] == key and last["attempt"] == i and
                          (last["state"] == "succeeded") == (i == len(attempts)), "Original sequence")
                reply = last["response"]
                check(reply["normalized"] == " ".join(reply["raw"].split())
                      and reply["meta"]["finish_reason"] == 'stop', "Incomplete or different response")
                if stage == "article":
                    check(parent.bytes("corpus/" + sid + ".txt") == reply["normalized"].encode(),
                          "Existing corpus changed")
                index[(sid, stage)] = request["payload"], reply
        save(local / "inheritance.json", dict(parent.lineage, replayed=[
            dict(source_id=sid, stage=name, request_payload_sha256=digest(req),
                 normalized_sha256=hexdigest(resp["normalized"].encode()))
            for (sid, name), (req, resp) in sorted(index.items())]))
    return index


def reuse(job, out):
    index = inherit_index(out)
    ref = index.get((job.sid, job.name))
    if ref is None:
        check(job.name == "article" and (job.sid, "summary") in index, "Missing first stage")
        cfg = read_record(out / "snapshot.json")["config"]
        if cfg.get("article_reasoning_effort"):
            check(job.payload['reasoning_effort'] == cfg["article_reasoning_effort"]
                  and job.payload['max_completion_tokens'] == cfg['article_max_completion_tokens'],
                  "Changed author mode or budget")
        return
    check(job.previous == 0 and job.complete is None and job.payload == ref[0],
          "Prohibited regeneration or different inherited request")
    job.complete = ref[1]


def resolve_previous(result, parent, synthetic):
    if parent is not None or synthetic:
        return parent
    # Called after generation. All files of the measured parent have just been checked.
    inherit_index(result / "generation")
    return Path(os.environ['SCIDAT_PARENT_WORKSPACE']) / 'runs' / STRICT / 'result'
