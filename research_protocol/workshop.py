"""Two interventions on the original 240 V51 assignments, with entirely different information paths."""
from collections import defaultdict
from pathlib import Path

from generation.records import digest
from pipeline.io import canonical, filehash, hexdigest, read
from .assignment import proposal as original
from .fresh_input import EXEMPLARS, REFRESH, partition

PARENT = "iter051-plain240-v2"
PANEL = REFRESH.parts[0][0]
EXAMPLE = "reference-work"
REVIEW = "refereed"
ARMS = {EXAMPLE:"iter058-reference240-v1",REVIEW:"iter059-refereed240-v1"}


def proposal(mode):
    base = original("writer-repeat")
    forms = read(Path(__file__).with_name("workshop.json"))
    suffix = base["delivery"]
    if mode==EXAMPLE:
        first,second = base["summary"],base["article"]
        for lang,f in second.items():
            f["text"] = f["text"].removesuffix("\n\n"+suffix[lang])+"\n\n"+forms["example"][lang]
        hypothesis = "An unrelated, disjoint work may convey writing conventions beyond instructions."
        delta = "Keep the exact V51 task, add one assigned reference to the author's context."
    else:
        first,second = forms["review"]["summary"],forms["review"]["article"]
        hypothesis = "Source-grounded external review can correct drift before publication."
        delta = "Review the original V51 machine draft using H. Supply only the review, brief and draft to its author."
    for lang,f in second.items():
        f["text"] += "\n\n"+suffix[lang]
    return dict(id="scidat-"+ARMS[mode],mode="commission",panel=PANEL,route=mode,parent=PARENT,
                summary=first,article=second,delivery=suffix,hypothesis=hypothesis,delta=delta,
                rationale="Use every assignment, keeping failed cases and measuring reuse from each input.")


def valid_writer(current,origin):
    base = original("writer-repeat")
    return (origin.get("id")=="scidat-"+PARENT and origin.get("panel")==PANEL and
            all(origin.get(k)==base[k] for k in ("summary","article","mode","delivery"))
            and current==proposal(EXAMPLE))


def check(ok,why):
    if not ok:
        raise ValueError(why)


def match(targets,examples):
    """Within a language, length quintile and role, use each document exactly once."""
    check(len(targets)==len(examples)==240 and not set(targets)&set(examples)
          and not {x["h"] for x in targets.values()}&{x["h"] for x in examples.values()},"Context leakage")
    def blocks(roles,tag):
        groups = defaultdict(list)
        for sid,d in roles.items():
            check(sid==d["group"],"Not a single-source group")
            groups[d["lang"],d["quintile"],d["role"]].append(sid)
        counts = {"train":20,"validation":2,"internal_test":2}
        check(len(groups)==30 and all(len(v)==counts[k[2]] for k,v in groups.items()),"Strata differ")
        return {k:sorted(v,key=lambda i:(digest(["reference-v1",tag,i]),i)) for k,v in groups.items()}
    a,b = blocks(targets,"task"),blocks(examples,"example")
    check(a.keys()==b.keys(),"Missing block")
    return {i:j for k in sorted(a) for i,j in zip(a[k],b[k],strict=True)}


def registered(root,design):
    from pipeline.iteration import sources_from
    panel = design.parts[0][0]
    directory = root/"datasets"/panel
    plan = read(root/"checks"/(design.name+".json"))
    receipt = read(root/"checks"/(panel+".json"))
    doc,sources = sources_from(directory)
    panels,roles = partition(doc["documents"],design)
    check(doc["dataset_id"]==panel and doc["selection"]["parent"]==design.name and
          plan["panels"][panel]==receipt and plan["roles"]==roles and panels[panel]==doc["documents"] and
          receipt["manifest_sha256"]==filehash(directory/"manifest.json") and
          receipt["roles_sha256"]==hexdigest(canonical(roles)) and len(sources)==240,"Intake drift")
    return roles,{s["source_id"]:s["text"] for s in sources},receipt
