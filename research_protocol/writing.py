"""Census of full responses before and after balance. No text leaves the lab."""
from collections import Counter
import csv
from pathlib import Path
import re
import statistics
import sys
import unicodedata

from generation.records import read_record
from pipeline.io import filehash, hexdigest, read, save


def words(s):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold())


def grams(seq, k):
    for i in range(len(seq) - k + 1):
        yield tuple(seq[i:i+k])


def coverage(seq, other, k):
    lookup = set(grams(other, k))
    count, end = 0, 0
    for i, block in enumerate(grams(seq, k)):
        if block in lookup:
            count += i + k - max(end, i)
            end = i + k
    return count


def repeats(seq, k):
    seen = {}
    for i, g in enumerate(grams(seq, k)):
        if i - seen.setdefault(g, i) >= k:
            return True
    return False


def stats(text, source):
    g, h = words(text), words(source)
    if not g or not h:
        raise ValueError("Text without lexical positions")
    return dict(chars=len(text), words=len(g), char_ratio=len(text)/len(source),
                word_ratio=len(g)/len(h), g_from_h_10=coverage(g, h, 10)/len(g),
                copy50=coverage(g, h, 50), repeat50=repeats(g, 50), human_repeat50=repeats(h, 50),
                common_vocab=len(set(g) & set(h)) / len(set(g) | set(h)))


def stage_info(root, sid, stage):
    folder = root / 'generation/documents' / hexdigest(sid.encode()) / stage
    attempts = sorted(folder.glob("attempt-*.json"))
    if not attempts:
        inherited = list((root / 'provenance').glob("*/generation/documents/" + folder.parent.name + "/" + stage))
        if not inherited:
            return None
        if len(inherited) != 1:
            raise ValueError("Ambiguous origin")
        attempts = sorted(inherited[0].glob("attempt-*.json"))
        folder = inherited[0]
    request = read_record(folder / "request.json")
    record = read_record(attempts[-1])
    if (record["stage_sha256"] != request["stage_sha256"] or record["state"] != "succeeded"
            or request["stage"] != stage or request["source_id"] != sid):
        raise ValueError("Stage integrity")
    response = record["response"]
    if " ".join(response["raw"].split()) != response["normalized"]:
        raise ValueError("Text normalization")
    return request, response


def summarize(rows):
    ratios = [r["char_ratio"] for r in rows]
    if not ratios:
        return {"n": 0}
    out = dict(n=len(rows), median_GH=round(statistics.median(ratios), 4),
               median_common_vocab=round(statistics.median(r["common_vocab"] for r in rows), 4),
               short=sum(r["chars"] <= 5000 for r in rows),
               source_short=sum(r["source_chars"] <= 5000 for r in rows),
               median_copy10=round(statistics.median(r["g_from_h_10"] for r in rows), 5))
    for k in ("copy50", "repeat50", "human_repeat50"):
        out[k] = sum(bool(r[k]) for r in rows)
    return out


def inspect(root, destination):
    cfg = read(root / "conditions.json")
    rows = read(root / "cohort.json")
    membership = root / 'tables/memberships.csv'
    members = {}
    if membership.exists():
        with membership.open(encoding="utf-8-sig") as file:
            members = {d["source_id"]: d["status"] for d in csv.DictReader(file)}
    records, stages = [], []
    for row in rows:
        sid = row['source_id']
        path = root / row['source_path']
        if filehash(path) != row['source_sha256']:
            raise ValueError("Source checksum")
        for stage in ("summary", "article"):
            item = stage_info(root, sid, stage)
            if item is None:
                if row.get(stage + "_meta", None) and row[stage + "_meta"].get("status") == "complete":
                    raise ValueError("Missing complete stage")
                continue
            request, response = item
            if row[stage + "_meta"] != response["meta"]:
                raise ValueError("Stage metadata")
            usage = response["meta"].get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            stages.append(dict(source_id=sid, lang=row["lang"], stage=stage,
                               mode=request["payload"]["reasoning_effort"],
                               model=response["meta"].get("model"),
                               finish=response["meta"]["finish_reason"],
                               output=usage.get("completion_tokens"),
                               reasoning=details.get("reasoning_tokens", usage.get("reasoning_tokens"))))
            if stage != "article" or row["status"] != "ok":
                continue
            g = response['normalized']
            if (response["meta"]["finish_reason"] != 'stop' or
                    hexdigest(g.encode()) != row['article_sha256']
                    or filehash(root / row["article_path"]) != row['article_sha256']):
                raise ValueError("Output identity")
            records.append(dict(source_id=sid, lang=row["lang"], source_chars=row['source_chars'],
                                membership=members.get(sid), **stats(g, path.read_bytes().decode())))
    if len(records) != sum(r["status"] == "ok" for r in rows):
        raise ValueError("Unaccounted completed text")
    aggregates = {}
    for language in ("ru", "en", "ALL"):
        for gate in (["all", "official"] if members else ["all"]):
            part = [r for r in records if (language == "ALL" or r['lang'] == language)
                    and (gate == 'all' or r['membership'] == "ok")]
            aggregates[language + "/" + gate] = summarize(part)
    details = dict(run_id=cfg["run_id"], conditions_sha256=filehash(root / 'conditions.json'),
                   cohort_sha256=filehash(root / 'cohort.json'), totals=aggregates, records=records, stages=stages)
    save(destination, details)
    print(cfg["run_id"], "counts", dict(Counter((s['stage'], s['mode'], s['finish']) for s in stages)))
    for k, v in aggregates.items():
        if k.endswith("/all") or k == 'ALL/official':
            print(k, *[str(n) + "=" + str(x) for n, x in v.items()])


if __name__ == '__main__':
    inspect(Path(sys.argv[1]), Path(sys.argv[2]))
