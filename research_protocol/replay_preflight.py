"""Read-only replay checks. No transport, model or modification of responses."""
import argparse
from collections import Counter
import json
from pathlib import Path

from generation.protocol import source_inventory
from generation.records import digest, read_record
from pipeline.io import hexdigest
from . import replay_input, replay_middle as middle


ORIGINAL = "replay16-v19-80-v1"


def _check(condition):
    if not condition:
        raise ValueError("Inconsistent original V19 records or panel")


def candidates(source, lang):
    """Necessary conditions only. Maximize lexical overlap and minimize profile size.

    Every actual alignment must also match the source's full vocabulary. For
    V26 the first extract must fit on its own with at least one profile character.
    A positive result does not guarantee a match to a future generated brief.
    """
    text = " ".join(source.split())
    sentences = middle._BOUNDARY.split(text)
    possible = list(middle._align(sentences, [text]))
    try:
        middle._extract(possible, sentences, ".", lang, len(text) // 2)
    except middle.InvalidBrief as exc:
        if str(exc) != "no_eligible_excerpt":
            raise
        return bool(possible), False
    return True, True


def attempts(folder, sid, signature):
    path = folder / "documents" / hexdigest(sid.encode()) / "summary"
    records = sorted(path.glob("attempt-*.json"))
    if not records:
        return
    request = read_record(path / "request.json")
    key = digest(dict(snapshot_sha256=signature, source_id=sid, stage="summary",
                      request_sha256=digest(request["payload"])))
    _check((request["source_id"], request["stage"], request["stage_sha256"]) == (sid, "summary", key))
    for i, file in enumerate(records, 1):
        row = read_record(file)
        _check(file.name == f"attempt-{i:06d}.json" and row["attempt"] == i and row["stage_sha256"] == key)
        state = row["state"]
        _check(state in ("started", "failed", "rejected", "succeeded"))
        if state in ("started", "failed"):
            _check("response" not in row)
            continue
        answer = row["response"]
        _check(" ".join(answer["raw"].split()) == answer["normalized"])
        _check((state == "succeeded") == (row.get("reason") is None))
        _check(state != "succeeded" or i == len(records))
        yield row


def decision(source, row):
    answer = row["response"]
    # Preserve transport/completion and ordinary screening refusals. Only the
    # second-stage renderer of this family changes in the revised condition.
    if row.get("reason") not in (None, "summary_ambiguous_fields", "summary_empty_field",
                                 "summary_brief_over_half", "summary_no_eligible_evidence"):
        return "prior_screen_refusal"
    _check(answer["meta"]["finish_reason"] == "stop" and answer["meta"]["status"] == "complete")
    try:
        middle.transform("v19", "article", source["text"], answer["normalized"],
                         language=source["lang"], revised=True)
    except middle.InvalidBrief as exc:
        return str(exc)
    return "ok"


def inspect(sources, folder, signature):
    structural = {k: Counter(ru=0, en=0) for k in ("v19_no_alignment", "v26_no_candidate")}
    outcomes, first_valid = Counter(), Counter()
    totals = Counter(documents_with_attempts=0, documents_with_answers=0, answers=0,
                     original_valid=0, revised_valid=0, newly_valid=0, lost_valid=0)
    for source in sources:
        sid, lang = source["source_id"], source["lang"]
        aligned, extract = candidates(source["text"], lang)
        structural["v19_no_alignment"][lang] += int(not aligned)
        structural["v26_no_candidate"][lang] += int(not extract)
        records = list(attempts(folder, sid, signature))
        path = folder / "documents" / hexdigest(sid.encode()) / "summary"
        totals["documents_with_attempts"] += int(any(path.glob("attempt-*.json")))
        if not records:
            continue
        _check(len(records) <= 6)
        results = [decision(source, row) for row in records]
        outcomes.update(results)
        old = any(row["state"] == "succeeded" for row in records)
        new = "ok" in results
        totals.update(documents_with_answers=1, answers=len(records), original_valid=int(old),
                      revised_valid=int(new), newly_valid=int(new and not old), lost_valid=int(old and not new))
        if new:
            first_valid[results.index("ok") + 1] += 1
    for counts in structural.values():
        counts["all"] = counts["ru"] + counts["en"]
    return dict(panel_size=len(sources), structural=structural, documents=totals,
                revised_answers=outcomes, first_valid_answer=first_valid)


def check(root):
    from pipeline.iteration import sources_from

    replay_input.verify(root)
    _, sources = sources_from(root / "datasets" / replay_input.PANEL)
    folder = root / "lab/runs" / ORIGINAL / "result/generation"
    frozen = read_record(folder / "snapshot.json")
    _check(frozen["pair"]["id"] == ORIGINAL and frozen["synthetic"] is False
           and frozen["sources"] == source_inventory(sources))
    report = inspect(sources, folder, digest(frozen))
    _check(report["documents"]["answers"] == 66 and report["documents"]["documents_with_attempts"] == 26
           and report["documents"]["documents_with_answers"] == 22
           and report["documents"]["original_valid"] == 6)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(check(cli.parse_args().root.resolve(strict=True)), sort_keys=True))
