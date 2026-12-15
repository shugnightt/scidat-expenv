"""Alternative language-specific request rendering in the private experiment checkout."""
from string import Formatter


def validate_pair(pair):
    if not pair.get('id') or pair.get("mode") not in ("commission", "rewrite"):
        raise ValueError("Missing or unsupported study mode")
    stages = ("summary", "article") if pair["mode"] == "commission" else ("article",)
    if ("summary" in pair) != ("summary" in stages):
        raise ValueError("Wrong number of stages")
    hint = pair.get("word_hint", True)
    if type(hint) is not bool or not hint and pair["mode"] != "commission":
        raise ValueError("Invalid word hint policy")
    for stage in stages:
        block = pair[stage]
        if set(block) != {"ru", "en"}:
            raise ValueError("Language coverage")
        for form in block.values():
            if not isinstance(form['system'], str) or not form['system'].strip():
                raise ValueError("Empty system message")
            fields = []
            for _, key, spec, conv in Formatter().parse(form["text"]):
                if key is not None:
                    if spec or conv:
                        raise ValueError("Unexpected formatting")
                    fields.append(key)
            if sorted(fields) != (["text", "words"] if stage == "article" and hint else ["text"]):
                raise ValueError("Wrong placeholders")


def messages_for(template, stage, source, summary):
    form = template[source["lang"]]
    if stage == "summary" and summary is not None:
        raise ValueError("Unexpected intermediate input")
    if summary is not None and not summary.strip():
        raise ValueError("Empty intermediate input")
    material = source["text"] if summary is None else summary
    body = form["text"].format(text=material, words=len(source["text"].split()))
    return [{"role": "system", "content": form["system"]}, {"role": "user", "content": body}]


def verify_direct(parent, source, article):
    from generation.protocol import request
    from generation.records import digest
    from pipeline.io import hexdigest

    def checked(name):
        envelope = parent.json(name)
        if digest(envelope["record"]) != envelope["sha256"]:
            raise ValueError("Bad record digest")
        return envelope["record"]

    sid = source["source_id"]
    location = "generation/documents/" + hexdigest(sid.encode()) + "/"
    snap = checked("generation/snapshot.json")
    pair = snap["pair"]
    validate_pair(pair)
    if (pair["mode"] != "rewrite" or article["prompts_version"] != pair["id"]
            or article["summary_meta"] is not None or article["summary_chars"] != 0
            or any(p.startswith(location + "summary/") for p in parent.files)
            or snap["config"] != parent.conditions["settings"]["generation"]
            or snap["pair_sha256"] != digest(pair)
            or pair != parent.json("implementation/prompts/pair.json")):
        raise ValueError("Single-stage provenance mismatch")
    text = parent.bytes(article["source_path"]).decode("utf-8")
    payload = request(snap["config"], pair["article"], "article", dict(source, text=text))
    record = checked(location + "article/request.json")
    key = digest(dict(snapshot_sha256=digest(snap), source_id=sid, stage="article",
                      request_sha256=digest(payload)))
    if record != dict(source_id=sid, stage="article", stage_sha256=key, payload=payload):
        raise ValueError("Direct generation request mismatch")
    files = sorted(n for n in parent.files if n.startswith(location + "article/attempt-"))
    if not files:
        raise ValueError("Missing attempts")
    for i, name in enumerate(files, 1):
        row = checked(name)
        if (row["stage_sha256"] != key or row["attempt"] != i
                or (row["state"] == "succeeded") != (i == len(files))):
            raise ValueError("Direct generation attempt mismatch")
    answer = row["response"]
    if (answer["meta"] != article["article_meta"]
            or " ".join(answer["raw"].split()) != answer["normalized"]
            or hexdigest(answer["normalized"].encode()) != article["article_sha256"]):
        raise ValueError("Direct generation output mismatch")
