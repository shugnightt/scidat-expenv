"""Fixed template comparison for source-conditioned writers at matching exposure."""
from pipeline.io import read
from .assignment import MODULE, PANEL

TASK = "iter044-task120-v1"
EXTRACT = {"task-extract":"iter049-context120-v1", "extract-only":"iter050-extract120-v1"}


def proposal(mode):
    label = EXTRACT[mode]
    pair = read(MODULE/"commission.json")
    suffix = read(MODULE/"delivery.json")
    instructions = read(MODULE/"extracts.json")
    for lang, block in pair["article"].items():
        extra = dict(instructions[lang])
        block["system"] += "\n\n"+extra.pop("guidance")
        block.update(extra,passages=mode)
        block["text"] += "\n\n"+suffix[lang]
    if mode=="task-extract":
        pair["summary"] = read(MODULE/"task_only.json")
    else:
        pair.pop("summary")
        pair["mode"] = "rewrite"  # Single-call execution path. No full-source rewrite.
    pair.update(id="scidat-"+label, panel=PANEL, delivery=suffix, writer_condition=mode,
                hypothesis="Can an inferred assignment improve on sparse source contexts alone?",
                delta="Use a quarter-budget set of unedited SaT contexts in both writer requests.",
                rationale="Keep the word count hint, settings, passages and delivery fixed.")
    return pair


def valid_writer(current, origin):
    return (current==proposal("task-extract") and origin.get("id")=="scidat-"+TASK and
            origin.get("mode")=="commission" and origin.get("panel")==PANEL and
            origin.get("summary")==current["summary"] and origin.get("delivery")==current["delivery"])
