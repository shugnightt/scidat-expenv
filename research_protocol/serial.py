"""Two consecutive writing turns on the identical frozen V42 assignment."""
from pipeline.io import read
from .assignment import MODULE, PANEL, PARENT, proposal as writer, valid_writer as baseline

MODE = "serial"
NAME = "iter057-serial120-v1"


def proposal():
    origin = writer("writer-repeat")
    commands = read(MODULE/"serial.json")
    stages = {"article":{},"continuation":{}}
    for lang,task in commands.items():
        suffix = origin["delivery"][lang]
        original = origin["article"][lang]
        head = original["text"].removesuffix("\n\n"+suffix)
        if head==original["text"]:
            raise ValueError("Missing original delivery line")
        for stage,slot in (("article","first"),("continuation","last")):
            stages[stage][lang] = dict(system=original["system"], text=head+"\n\n"+task[slot]+"\n\n"+suffix)
    return dict(id="scidat-"+NAME,mode="commission",panel=PANEL,parent=PARENT,process=MODE,
                summary=origin["summary"],delivery=origin["delivery"],join="one-space",**stages,
                hypothesis="Two successive writing turns may alter local exposition and the lexical "
                           "response at fixed material without exposing human prose to the writer.",
                delta="One complete opening, then one complete continuation. Keep the whole opening.",
                rationale="Use all assignments. No plan, selection, length gate, truncation or regeneration.")


def valid_writer(current, origin):
    return current==proposal() and baseline(writer("writer-repeat"),origin)
