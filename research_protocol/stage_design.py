"""Cross the two registered message pairs, holding both model settings fixed."""
from copy import deepcopy
from pathlib import Path

from generation.records import digest
from generation.verify_v2 import PAIR_SHA256
from pipeline.io import hexdigest, read

MODULE = Path(__file__).parent
PANEL = "refresh240-development-v1"
PLAIN = "iter051-plain240-v2"
OLD = "iter053-outline240-v1"
# Run, synopsis first, detailed author, archive for first-stage responses if any.
DESIGN = {
    "notes-detailed": (OLD, True, True, None),
    "notes-plain": ("iter054-notes-task240-v1", True, False, OLD),
    "task-detailed": ("iter055-task-detailed240-v1", False, True, PLAIN),
}


def task():
    baseline = read(MODULE/"commission.json")
    for lang, suffix in read(MODULE/"delivery.json").items():
        baseline["article"][lang]["text"] += "\n\n"+suffix
    return baseline


def proposal(mode, v2):
    if digest(v2)!=PAIR_SHA256 or v2["id"]!="v2":
        raise ValueError("Not the historical V2 message pair")
    name,notes,detailed,parent = DESIGN[mode]
    plain = task()
    return dict(id="scidat-"+name, panel=PANEL, mode="commission", stage_condition=mode,
                summary=deepcopy((v2 if notes else plain)["summary"]),
                article=deepcopy((v2 if detailed else plain)["article"]),
                parent_first=parent, legacy_digest=PAIR_SHA256,
                hypothesis="Synopsis and writer may make separate contributions to the trade-off.",
                delta="Use the specified historical messages with the common V51 generation settings.",
                rationale="Cross the two message pairs without modifying an inherited brief.")


def legacy_message(block,stage):
    hashes = {"summary":"464d2fbb46662ab52bd1382c62cf5aa906554fcd6d5ff994610110520dcca9d5",
              "article":"e1a173f228cb16fb2eec47fd60dc37c94e023940e962bfe8ba1cd1fe8a64476c"}
    return (block.get("system")=="" and hexdigest(block["text"].encode())==hashes[stage])


def valid_writer(current, origin):
    spec = DESIGN.get(current.get("stage_condition"))
    if not spec:
        return False
    name,_,detailed,parent = spec
    plain = task()
    return (parent is not None and current["id"]=="scidat-"+name
            and current["parent_first"]==parent and origin["id"]=="scidat-"+parent
            and current["panel"]==origin["panel"]==PANEL
            and current["mode"]==origin["mode"]=="commission"
            and current["summary"]==origin["summary"] and current["article"]!=origin["article"]
            and current["legacy_digest"]==PAIR_SHA256
            and legacy_message((current if detailed else origin)["article"],"article")
            and (detailed or legacy_message(current["summary"],"summary"))
            and (origin if detailed else current)["article"]==plain["article"]
            and (origin["summary"]==plain["summary"] if detailed else
                 origin.get("stage_condition")=="notes-detailed" and origin["legacy_digest"]==PAIR_SHA256))
