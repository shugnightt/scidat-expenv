"""Render the original V2 or V38 message shape separately at each stage."""
from string import Formatter


def validate_pair(pair):
    if not pair.get("id") or pair.get("mode")!="commission":
        raise ValueError("Missing or unsupported message pair")
    for key in ("summary","article"):
        block = pair[key]
        old = "text" in block
        if not old and set(block)!={"ru","en"}:
            raise ValueError("Language coverage")
        if old:
            fields = ({"language","content_label","profile_label","content_length_target","text"}
                      if key=="summary" else {"language","source_length","text"})
        else:
            fields = {"text","words"} if key=="article" else {"text"}
        for template in ([block] if old else block.values()):
            if (not isinstance(template["system"],str)
                    or bool(template["system"].strip())==old):
                raise ValueError("Wrong system role")
            found = set()
            for _,name,spec,conversion in Formatter().parse(template["text"]):
                if name is not None:
                    if spec or conversion:
                        raise ValueError("Formatting modifiers")
                    found.add(name)
            if fields!=found:
                raise ValueError("Missing or unexpected fields")


def messages_for(template, stage, source, summary):
    if stage not in ("summary","article") or (stage=="summary")!=(summary is None):
        raise ValueError("Wrong stage for the supplied reply")
    if summary is not None and not summary.strip():
        raise ValueError("Empty brief")
    raw = source["text"]
    lang = source["lang"]
    form = template if "text" in template else template[lang]
    text = form["text"].format(language=lang, text=raw if summary is None else summary,
                               content_label="Содержание", profile_label="Профиль",
                               content_length_target=round(len(" ".join(raw.split()))*.30),
                               source_length=len(raw), words=len(raw.split()))
    system = [dict(role="system",content=form["system"])] if form["system"] else []
    return system+[dict(role="user",content=text)]
