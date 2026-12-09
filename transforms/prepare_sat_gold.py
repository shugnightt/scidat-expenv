"""Verify the approved pilot reference and export only its unique parent documents."""
import argparse
import json
from pathlib import Path
import zipfile

from pipeline.io import canonical, filehash, hexdigest, read, safe_parts, save


def approved_gold(review, pilot, output):
    review_receipt = read(review.with_suffix(".receipt.json"))
    pilot_receipt = read(pilot.with_suffix(".receipt.json"))
    for path, receipt in ((review, review_receipt), (pilot, pilot_receipt)):
        if (filehash(path) != receipt["sha256"]
                or path.stat().st_size != receipt.get("size", receipt.get("bytes"))):
            raise ValueError(f"Исходный архив не совпал с квитанцией {path}")
    if (review_receipt["parent_archive_sha256"] != pilot_receipt["sha256"]
            or pilot_receipt["boundary"] != "verified_archive_ready"):
        raise ValueError("Разметка относится к другому родителю")
    with zipfile.ZipFile(review) as blind_zip, zipfile.ZipFile(pilot) as articles:
        manifest = json.loads(blind_zip.read("manifest.json"))
        declared = {i["path"]: i for i in manifest["files"]}

        def artifact(name):
            data = blind_zip.read(name)
            if hexdigest(data) != declared[name]["sha256"] or len(data) != declared[name]["bytes"]:
                raise ValueError("Изменён артефакт " + name)
            return json.loads(data)

        answers = artifact("blind/answers.json")
        approval = artifact("blind/user-approval.json")
        cards = artifact("blind/blind.json")
        if (approval["decision"] != "approved" or approval["candidate_sha256"] != hexdigest(canonical(answers))
                or approval["bundle"] != answers["bundle"] or approval["bundle"] != cards["bundle"]):
            raise ValueError("Утверждение эталона не совпало с ответами и фрагментами")
        index = {x["id"]: x for x in artifact("blind/index.json")["rows"]}
        fragments = {x["id"]: x for x in cards["fragments"]}
        cohort = {x["source_id"]: x for x in json.loads(articles.read("cohort.json"))}
        if set(index) != set(fragments) or set(index) != {x["id"] for x in answers["rows"]}:
            raise ValueError("Разные составы слепой панели")
        docs, excerpts, original_paths = {}, [], {}
        output.mkdir(parents=True, exist_ok=False)
        texts = output / "articles"
        texts.mkdir()
        for answer in answers["rows"]:
            key = answer["id"]
            card, ref = fragments[key], index[key]
            row = cohort[ref["source_id"]]
            side = {"human": "source", "generated": "article"}[ref["origin"]]
            sha = ref["document_sha256"]
            name = row[side + "_path"]
            safe_parts(name)
            data = articles.read(name)
            text = data.decode("utf-8")
            start = card["absolute_start"]
            if (row["status"] != "ok" or row["lang"] != ref["lang"] or hexdigest(data) != sha
                    or row[side + "_sha256"] != sha or not answer["reviewed"] or answer["unresolved"]
                    or text[start:start + len(card["text"])] != card["text"]
                    or hexdigest(card["text"].encode()) != card["fragment_sha256"]):
                raise ValueError("Нет подтверждения текста или границ " + key)
            path = "articles/" + sha + ".txt"
            docs[sha] = dict(sha256=sha, path=path, chars=len(text), bytes=len(data))
            original_paths[sha] = name
            (output / path).write_bytes(data)
            excerpts.append(dict(id=key, sha256=sha, lang=ref["lang"], origin=ref["origin"],
                                 source_id=ref["source_id"], features=ref["features"],
                                 starts=answer["starts"], score_start=card["score_start"], score_end=card["score_end"]))
        projected = dict(schema_version=1, pilot_archive_sha256=pilot_receipt["sha256"],
                         review_archive_sha256=review_receipt["sha256"], approved_answers_sha256=approval["candidate_sha256"],
                         documents=list(docs.values()), excerpts=excerpts, original_paths=original_paths)
        save(output / "gold.json", projected)
        return projected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--review", type=Path, required=True)
    cli.add_argument("--pilot", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = approved_gold(args.review, args.pilot, args.output)
    print(len(result["documents"]), "documents,", len(result["excerpts"]), "approved excerpts")
