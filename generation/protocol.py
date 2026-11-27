"""Resolve validated configuration and the effective wire payload for each stage."""
import hashlib
import math
from pathlib import Path
from string import Formatter
from urllib.parse import urlsplit

from .records import load

MODULE = Path(__file__).resolve().parent
PAIR_PATH = MODULE.parent / "prompts" / "pair.json"
STAGES = ("summary", "article")


def settings(overrides):
    config = load(MODULE / "defaults.json")
    unknown = set(overrides) - config.keys()
    if unknown:
        raise ValueError("Unknown generation configuration fields: " + ", ".join(sorted(unknown)))
    config.update(overrides)
    endpoint = urlsplit(config["base_url"])
    if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
            or endpoint.password is not None or endpoint.query or endpoint.fragment):
        raise ValueError("base_url requires an HTTPS endpoint without credentials, query or fragment")
    if not isinstance(config["model"], str) or not config["model"].strip():
        raise ValueError("Missing generation model ID")
    concurrency = config["concurrency"]
    if type(concurrency) is not int or not 1 <= concurrency <= 20:
        raise ValueError("concurrency must be an integer from 1 to 20")
    if concurrency < 20 and not (isinstance(config["concurrency_reason"], str)
                                  and config["concurrency_reason"].strip()):
        raise ValueError("Reduced concurrency requires an observed cause in concurrency_reason")
    if config["reasoning_effort"] != "max":
        raise ValueError("The selected DeepSeek protocol requires max reasoning")
    for key in ("max_attempts", "article_max_completion_tokens"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("timeout_seconds", "stream_deadline_seconds", "retry_initial_seconds", "retry_max_seconds"):
        if type(config[key]) not in (float, int) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if config["retry_max_seconds"] < config["retry_initial_seconds"]:
        raise ValueError("Invalid retry interval")
    if config["seed"] is not None and type(config["seed"]) is not int:
        raise ValueError("seed must be an integer or null")
    for key, maximum in (("temperature", 2), ("top_p", 1)):
        value = config[key]
        if value is not None and (type(value) not in (float, int) or not 0 <= value <= maximum):
            raise ValueError(f"Invalid {key}")
    return config


def source_inventory(sources):
    seen = set()
    rows = []
    for source in sources:
        sid = source["source_id"]
        if not isinstance(sid, str) or not sid.strip() or sid in seen:
            raise ValueError("Generation requires unique, nonempty source IDs")
        if source["lang"] not in ("ru", "en") or not isinstance(source["text"], str) or not source["text"].strip():
            raise ValueError(f"Missing text or invalid language for source {sid}")
        seen.add(sid)
        rows.append({"source_id": sid, "lang": source["lang"],
                     "source_sha256": hashlib.sha256(source["text"].encode("utf-8")).hexdigest()})
    return sorted(rows, key=lambda row: row["source_id"])


def parameters(source, summary=None):
    source_text = source["text"]
    return {"language": source["lang"], "text": source_text if summary is None else summary,
            "content_label": "Содержание", "profile_label": "Профиль",
            "content_length_target": round(len(" ".join(source_text.split())) * 0.30),
            "source_length": len(source_text)}


def validate_pair(pair):
    if not isinstance(pair["id"], str) or not pair["id"]:
        raise ValueError("Missing template version")
    allowed = {"summary": {"language", "content_label", "profile_label", "content_length_target", "text"},
               "article": {"language", "source_length", "text"}}
    for stage in STAGES:
        template = pair[stage]
        fields = set()
        for _, field, spec, conversion in Formatter().parse(template["text"]):
            if field is not None:
                if field not in allowed[stage] or spec or conversion:
                    raise ValueError(f"Unsupported {stage} placeholder {field}")
                fields.add(field)
        if "text" not in fields or not isinstance(template["system"], str):
            raise ValueError(f"Invalid {stage} template")


def request(config, template, stage, source, summary=None):
    messages = []
    if template["system"]:
        messages.append({"role": "system", "content": template["system"]})
    messages.append({"role": "user", "content": template["text"].format(**parameters(source, summary))})
    body = {"model": config["model"], "messages": messages, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": config["reasoning_effort"],
            "chat_template_kwargs": {"thinking": True}}
    for key in ("seed", "temperature", "top_p"):
        if config[key] is not None:
            body[key] = config[key]
    if stage == "article":
        body["max_completion_tokens"] = config["article_max_completion_tokens"]
    return body
