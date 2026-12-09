"""Published track identities and evidence required by their native readers."""
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def source_revisions():
    return json.loads(Path(__file__).with_name("source-revisions.json").read_text("utf-8"))["tracks"]


_RULES = {
    "gpt2": ("English release", "WebText or a size-specific output file", "one JSONL text"),
    "hc3": ("English release", "label in unfiltered full test answers", "one answer"),
    "ghostbuster": ("English release", "author directories plus published test membership by ID", "one file"),
    "mgtbench": ("English release", "human/model columns plus published test membership by ID", "one response"),
    "mage": ("English release", "official CSV label, 1 human and 0 generated", "one text"),
    "m4": ("English release", "human_text/machine_text plus published test membership by ID", "one document"),
    "outfox": ("English release", "native human/model lists", "one essay"),
    "tweepfake": ("English release", "account.type of original CSV", "one tweet"),
    "semeval24-mono": ("English subtask", "official binary gold by ID", "one subtask A text"),
    "semeval24-multi": ("native language or exact matched official metadata", "official binary gold by ID", "one subtask A text"),
    "ruatd": ("Russian track", "official H/M gold by Id", "one test text"),
    "dagpap22": ("English track", "official fake gold by id", "one scientific excerpt"),
    "pan24": ("declared language on each source", "main test gold and persistent source IDs", "one distinct source article"),
    "autex23-eng": ("English release directory", "official subtask 1 gold", "one text"),
    "autex23-esp": ("Spanish release directory", "official subtask 1 gold", "one text"),
    "iberautex": ("published language column", "official subtask 1 gold", "one text"),
    "mgt1-mono": ("English subtask A", "published final test with label", "one test record"),
    "mgt1-multi": ("published lang/language field", "published final test with label", "one test record"),
    "llmtrace-en": ("native lang=eng", "official human/ai classification gold", "one classification record"),
    "llmtrace-ru": ("native lang=ru", "official human/ai classification gold", "one classification record"),
}


def evidence(slug):
    language, gold, unit = _RULES[slug]
    access = ("authenticated competition test and gold" if slug in {"ruatd","dagpap22"} else
              "research access via TIRA and Zenodo" if slug == "pan24" else "publisher release")
    return {"track_id": slug, "publication": "LLMTrace Table 2" if slug.startswith("llmtrace-") else "Gritsai Table 3",
            "access": access, "partition": "official test", "language_evidence": language,
            "label_evidence": gold, "document_unit": unit, "classes":["human","machine"],
            "historical_release": source_revisions().get(slug)}
