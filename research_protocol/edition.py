"""An editor sees two actual drafts made from one fully verified writing brief."""
from pipeline.io import read
from .assignment import FIXED, MODULE, PANEL, PARENT, proposal as writer, valid_writer as is_repeat

CONTROL = "writer-repeat"
REPEAT = FIXED[CONTROL][0]
MODE = "synthesis"
NAME = "iter056-synthesis120-v1"


def proposal():
    origin = writer(CONTROL)
    editor = read(MODULE/"edition.json")
    for lang, block in editor.items():
        block["text"] += "\n\n"+origin["delivery"][lang]
    return dict(id="scidat-"+NAME, mode="commission", panel=PANEL, editor=MODE,
                drafts=[PARENT,REPEAT], summary=origin["summary"], article=editor,
                delivery=origin["delivery"], order="alternate-within-language-sha256-v1",
                hypothesis="Editing two actual complete drafts together may preserve subject matter "
                           "and reduce divergence without feeding the editor the human article.",
                delta="Reuse the inherited original assignment and both drafts. One new editorial pass.",
                rationale="Use every input with its two observed versions and preserve both controls.")


def valid_writer(current, origin):
    return current==proposal() and is_repeat(writer(CONTROL),origin)
