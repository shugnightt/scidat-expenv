"""Render the two-stage Russian and English prompts."""
from string import Formatter


def validate_pair(pair):
    if not pair.get('id') or pair.get("mode") != "commission":
        raise ValueError("Missing or unsupported study mode")
    stages = ("summary", "article")
    hint = pair.get("word_hint", True)
    if type(hint) is not bool:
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
