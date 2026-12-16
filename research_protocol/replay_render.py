"""Rendering in the isolated checkout. No network or study outcome input."""
from functools import lru_cache
import json
from pathlib import Path
from string import Formatter

from . import replay_early, replay_middle


@lru_cache(maxsize=1)
def active():
    path = Path(__file__).resolve().parents[1] / "prompts/pair.json"
    return json.loads(path.read_text(encoding="utf-8"))


def validate_pair(pair):
    if pair != active() or not pair.get("id") or not pair.get("key"):
        raise ValueError("Unpinned template or version")
    direct = pair["kind"] == "direct"
    if (pair["mode"] != ("rewrite" if direct else "commission")
            or direct == ("summary" in pair)):
        raise ValueError("Wrong number of stages")
    for stage in (("article",) if direct else ("summary", "article")):
        if set(pair[stage]) != {"ru", "en"}:
            raise ValueError("Incomplete language coverage")
        for form in pair[stage].values():
            if not isinstance(form["system"], str) or not form["text"].strip():
                raise ValueError("Invalid instruction")
            if "context_sha256" not in pair:
                fields = [k for _, k, _, _ in Formatter().parse(form["text"]) if k]
                if fields.count("text") != 1:
                    raise ValueError("Exactly one input required")


def messages_for(template, stage, source, summary):
    pair = active()
    key, lang, h = pair["key"], source["lang"], source["text"]
    if (template != pair[stage] or stage not in {"summary", "article"}
            or (summary is not None) != (stage == "article" and pair["kind"] == "summary")
            or summary is not None and not summary.strip()):
        raise ValueError("Stage or input mismatch")
    form = template[lang]
    if "context_sha256" in pair:
        from .replay_context import messages
        return messages(key, form, source, pair["context_sha256"], summary)
    params = dict(language=lang, text=h if summary is None else summary,
                  content_label="Содержание", profile_label="Профиль",
                  content_length_target=round(len(" ".join(h.split())) * 0.30),
                  source_length=len(h), words=len(h.split()))
    if key in replay_early.ARMS:
        params = replay_early.parameters(key, lang, stage, params, h)
    method = replay_middle.REVISED.get(key, key)
    if method in replay_middle.ARMS:
        params = replay_middle.parameters(method, lang, stage, params)
        params["text"] = replay_middle.transform(method, stage, h, summary, language=lang,
                                                 revised=method != key)
    prefix = [{"role": "system", "content": form["system"]}] if form["system"] else []
    return prefix + [{"role": "user", "content": form["text"].format(**params)}]


def additional_reason(stage, response, source):
    key, text = active()["key"], response["normalized"]
    method = replay_middle.REVISED.get(key, key)
    if stage == "article" and "◇" in text and method in (
            "v13", "v15", "v16", *replay_middle.ARMS):
        return "article_internal_separator"
    if stage == "summary" and method in replay_middle.ARMS:
        try:
            replay_middle.transform(method, "article", source["text"], text,
                                    language=source["lang"], revised=method != key)
        except replay_middle.InvalidBrief as e:
            return "summary_" + str(e)
    return None
