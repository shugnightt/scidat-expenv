"""V34–48 and V51–55 under the common plain-text delivery policy.

Article messages already include delivery. Optional sampler fields apply to the
writer only. The runner decides which identical first-stage replies to share.
"""
from copy import deepcopy
from pathlib import Path

from pipeline.io import read
from .assignment import proposal
from .replay_legacy import ARMS as LEGACY

MODULE = Path(__file__).parent
PLAIN = proposal("writer-repeat")
LEGACY_DELIVERY = {"ru": "Не используйте разметку Markdown.", "en": "Do not use Markdown formatting."}


def _direct():
    article = read(MODULE / "rewrite.json")["article"]
    boundary = "\n\n---\n{text}"
    for language, template in article.items():
        if not template["text"].endswith(boundary) or template["text"].count(boundary) != 1:
            raise ValueError("Unexpected rewrite boundary")
        # The divider separates the request from the full human text.
        template["text"] = (template["text"].removesuffix(boundary) + "\n\n"
                            + PLAIN["delivery"][language] + boundary)
    return dict(article=article, first="low", writer="low", kind="direct",
                note="V35b direct rewrite. The writer sees the entire source.")


def _brief(note, *, first_file=None, specialist=False, mode=None, effort="low", **sampling):
    pair = proposal(mode) if mode else PLAIN
    article = deepcopy(pair["article"])
    if specialist:
        for language, system in read(MODULE / "specialist.json").items():
            article[language]["system"] = system
    summary = read(MODULE / first_file) if first_file else deepcopy(pair["summary"])
    return dict(summary=summary, article=article, first="low", writer=effort,
                kind="summary", note=note, **sampling)


def _cross(note, *, notes, detailed):
    outline = LEGACY["v02"]
    summary = deepcopy((outline if notes else PLAIN)["summary"])
    article = deepcopy((outline if detailed else PLAIN)["article"])
    if detailed:
        for language, template in article.items():
            template["text"] += "\n\n" + LEGACY_DELIVERY[language]
    return dict(summary=summary, article=article, first="low", writer="low",
                kind="summary", note=note)


ARMS = {
    "v35b": _direct(),
    "v37a": _brief("V37a uses the V42 assignment and messages with max writer effort.", effort="max"),
    "v39": _brief("Evidence-first assignment for the standard writer.", first_file="evidence.json"),
    "v40": _brief("Standard assignment for the specialist writer.", specialist=True),
    "v41": _brief("Evidence-first assignment for the specialist writer.",
                  first_file="evidence.json", specialist=True),
    "v42": _brief("V42 ordinary request, source word-count hint and plain-text delivery."),
    "v43": _brief("Linked working materials in the request.", first_file="materials.json"),
    "v44": _brief("Task alone, without accompanying working materials.", first_file="task_only.json"),
    "v45": _brief("Omit the source word-count hint.", mode="hint-absent"),
    "v46": _brief("Referential continuity with the source word-count hint.", mode="continuity"),
    "v47": _brief("Referential continuity without the source word-count hint.", mode="open-continuity"),
    "v52": _brief("A colleague hands over the task, evidence and conventions.", first_file="colleague.json"),
    "v53": _cross("V2 synopsis and V2 writer at low effort with a plain-text instruction.",
                  notes=True, detailed=True),
    "v54": _cross("Planned V2 synopsis and V42 writer. No historical generation for this cross.",
                  notes=True, detailed=False),
    "v55": _cross("Planned V42 request and V2 writer at low effort with a plain-text instruction.",
                  notes=False, detailed=True),
    "t70": _brief("V42 with writer temperature 0.70.", temperature=0.70),
    "t115": _brief("V42 with writer temperature 1.15.", temperature=1.15),
    "p85": _brief("V42 with writer top_p 0.85.", top_p=0.85),
}

# Equivalences apply after harmonizing delivery, admission and completion budget.
# These aliases never imply equality of historic responses or their measurements.
ALIASES = {
    "v34": "v42", "v34b": "v42",
    "v35": "v35b", "v35a": "v35b",
    "v36": "v37a", "v36a": "v37a", "v36b": "v42",
    "v37b": "v42", "v38": "v42", "v48": "v42", "v51": "v42",
    "night14-a-60-v1": "v42", "night14-b-60-v1": "v42",
    "night14-repeat-large-260-v1": "v42",
    "night14-t70-60-v1": "t70", "night14-t115-60-v1": "t115",
    "night14-p85-60-v1": "p85", "night14-p85-large-260-v1": "p85",
}
