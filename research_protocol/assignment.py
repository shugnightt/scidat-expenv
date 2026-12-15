"""Cross the word-count hint with reasoning about the same objects in the same assignment."""
from copy import deepcopy
from pathlib import Path

from pipeline.io import read

MODULE = Path(__file__).parent
PARENT = "iter042-plain120-v1"
PANEL = "fresh120-discovery-v1"
# Run, report source word count to the writer, add referential continuity instruction.
FIXED = {
    "hint-absent": ("iter045-open120-v1", False, False),
    "continuity": ("iter046-linked120-v1", True, True),
    "open-continuity": ("iter047-open-linked120-v1", False, True),
    "writer-repeat": ("iter048-author-repeat120-v1", True, False),
}


def proposal(mode):
    label, hint, link = FIXED[mode]
    pair = deepcopy(read(MODULE/"commission.json"))
    suffix = read(MODULE/"delivery.json")
    task = read(MODULE/"continuity.json")
    for lang, block in pair["article"].items():
        if not hint:
            block["text"] = "{text}"
        if link:
            block["system"] += "\n\n"+task[lang]
        block["text"] += "\n\n"+suffix[lang]
    pair.update(id="scidat-"+label, panel=PANEL, parent_writer=PARENT, delivery=suffix,
                word_hint=hint, continuity=link, writer_condition=mode,
                hypothesis="Test the requested extent and sustained reference at fixed working material.",
                delta="Reuse the baseline brief exactly. Set word_hint and continuity per study design.",
                rationale="Use all original assignments. Separate the writer repeat from source replication.")
    return pair


def valid_writer(current, origin):
    mode = current.get("writer_condition")
    if mode not in FIXED or current!=proposal(mode):
        return False
    baseline = proposal("writer-repeat")
    return (origin.get("id")=="scidat-"+PARENT and origin.get("panel")==PANEL and
            all(origin.get(k)==baseline[k] for k in ("summary","mode","article","delivery")))
