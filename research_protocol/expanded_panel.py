"""Common old+refresh training split and one preassigned G per original in the mixed corpus."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path

from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.segment_source import documents, open_parent
from .cross_source import Join, register, ID as PREVIOUS
from .fresh_input import REFRESH
from .measured_panel import NAME as EARLIER, panel as previous
from .paired_grid import members
from .paired_panel import ROLES, external
from .replication import ensure, seal
from .replenishment import AUDIT, audit as plain
from .stage_design import OLD, PLAIN
from .stage_trial import ID, audit as outline
from .workshop import registered

NAME = "paired-transfer-expanded-59-v1"
ARMS = ("outline","brief","mixed")
METHOD = dict(outline=(OLD,"v2"),brief=(PLAIN,"v38"))


def assignment(grouped):
    """Fixed order, without looking at generated output or any of the scores."""
    strata = defaultdict(list)
    for sid,row in grouped.items():
        key = (row["intake"],row["lang"],row["role"],row["quintile"])
        strata[key].append(sid)
    choice = {}
    for key,ids in sorted(strata.items()):
        offset = int(digest(["mixed-59-v1","orientation",key]),16)%2
        order = sorted(ids,key=lambda i:(digest(["mixed-59-v1","source",i]),i))
        choice.update({i:ARMS[(j+offset)%2] for j,i in enumerate(order)})
        counts = Counter(choice[i] for i in ids)
        ensure(abs(counts["outline"]-counts["brief"])<=1,"Unbalanced mixture")
    return choice


def original_pairs(root,verify):
    sample,registry = previous(root,verify)
    slot,grouped = {},{}
    for arm,(_,old) in METHOD.items():
        slot[arm] = {}
        for role in ROLES:
            data = sample[old][role]
            for h,g in zip(data[::2],data[1::2],strict=True):
                i = h["source_id"]
                ensure(i==g["source_id"] and h["label"]==0 and g["label"]==1 and
                       h["group"]==g["group"] and i not in slot[arm],"Old pair")
                row = dict(intake="old",lang=h["lang"],role=role,quintile=h["quintile"],group=h["group"])
                ensure(grouped.setdefault(i,row)==row,"Old role drift")
                slot[arm][i] = (h,g)
    ensure(len(grouped)==len(slot["brief"])==len(slot["outline"])==314,"Original panel changed")
    return slot,grouped,registry


def additional(root,recheck):
    """All assignments, even if excluded later, for overlap checking."""
    roles,bodies,receipt = registered(root,REFRESH)
    result,proof = {},{}
    for arm,(run,_) in METHOD.items():
        base = root/"lab/runs"/run/"result"
        if recheck:
            check = plain(root,"refresh-base",False) if run==PLAIN else outline(root,"notes-detailed",False)
            ensure(filehash(base/"cohort.json")==check["cohort"],"Unverified delivery")
        rows = read(base/"cohort.json")
        ensure(len(rows)==240 and {r["source_id"] for r in rows}==roles.keys() and
               filehash(base/"input/manifest.json")==receipt["manifest_sha256"],"New split drift")
        proof[run] = dict(cohort=filehash(base/"cohort.json"),manifest=receipt["manifest_sha256"])
        result[arm] = {}
        for row in rows:
            sid = row["source_id"]
            spec = roles[sid]
            ensure(sid==spec["group"]==row["duplicate_group"] and row["lang"]==spec["lang"]
                   and hexdigest(bodies[sid].encode())==row["source_sha256"]==spec["h"],"Target changed")
            def member(text,sha,label):
                ensure(hexdigest(text.encode())==sha,"New text changed")
                return dict(source_id=sid,lang=spec["lang"],group=sid,label=label,
                            quintile=spec["quintile"],text=text,sha=sha)
            pair = [member(bodies[sid],spec["h"],0)]
            if row["status"]=="ok":
                g = base.joinpath(*safe_parts(row["article_path"])).read_bytes().decode()
                ensure(row["article_meta"]["finish_reason"]=="stop","Partial response")
                pair.append(member(g,row["article_sha256"],1))
            else:
                ensure(row["status"]=="excluded" and row["reason"],"Unexplained loss")
            result[arm][sid] = pair
    return result,roles,proof


def overlap(root):
    """The earlier check covered all old training material and its intersections with tests."""
    old,groups,registry = original_pairs(root,False)
    extra,roles,receipts = additional(root,True)
    prior = root/"assessment"/PREVIOUS/"report.json"
    cfg = read(prior)
    ensure(cfg["code"]==filehash(Path(__file__).with_name("cross_source.py")) and
           not cfg["edges"] and cfg["split"]==filehash(root/EARLIER/"split.json") and
           not set(groups)&set(roles),"Need verified old panel and disjoint refresh")
    index,cases = Join(),{}
    def give(tag,role,x,store):
        register(index,cases,tag,role,x["group"],x["source_id"],x["label"],x["sha"],x["text"],store)
    for sid in sorted(roles):
        for arm in METHOD:
            for x in extra[arm][sid]:
                if x["label"] or arm=="brief":
                    give(arm if x["label"] else "H",roles[sid]["role"],x,True)
    n = len(cases)
    for sid in sorted(groups):
        for arm in METHOD:
            for x in old[arm][sid]:
                if x["label"] or arm=="brief":
                    give("old-"+arm,groups[sid]["role"],x,False)
    for k,spec in sorted(registry["external"].items()):
        for x in external(root,k,spec):
            give(k,"external",x,False)
    ensure(index.probes==n*(n-1)//2+n*(len(cases)-n),"Incomplete overlap census")
    cross = [e for e in index.links if cases[e["left"]]["role"]!=cases[e["right"]]["role"]]
    report = dict(code=filehash(Path(__file__)),prior=filehash(prior),source=receipts,
                  cases=cases,new=n,probes=index.probes,candidates=index.candidates,links=index.links,cross=cross)
    seal(root/NAME/"overlap.json",report)
    print("added",n,"checked",index.probes,"links",len(index.links),"across roles",len(cross),flush=True)
    ensure(not cross,"Resolve linked groups before training")


def bind(grouped,slot):
    ensure(len({v["group"] for v in grouped.values()})==len(grouped),"Duplicate training groups")
    choices = assignment(grouped)
    selected = {role:sorted(i for i,v in grouped.items() if v["role"]==role) for role in ROLES}
    arms = {arm:{role:[] for role in ROLES} for arm in ARMS}
    composition = {}
    for role,ids in selected.items():
        ensure(ids,"Empty role")
        composition[role] = dict(Counter(choices[i] for i in ids))
        for sid in ids:
            ensure(slot["brief"][sid][0]==slot["outline"][sid][0],"Paired H changed")
            for arm in ARMS:
                key = choices[sid] if arm=="mixed" else arm
                pair = slot[key][sid]
                ensure(len(pair)==2 and [r["label"] for r in pair]==[0,1] and
                       all(r["group"]==grouped[sid]["group"] and r["source_id"]==sid
                           and r["lang"]==grouped[sid]["lang"] and r["quintile"]==grouped[sid]["quintile"]
                           for r in pair),"Broken paired labels")
                arms[arm][role].extend(dict(r) for r in pair)
    ensure(sum(map(len,selected.values()))==len(grouped),"Missing role")
    return arms,dict(roles=selected,choices=choices,composition=composition)


def panel(root,check=False):
    """Use only the official intersections. Never admit a training sample from a missing outcome."""
    slot,groups,prior = original_pairs(root,check)
    extra,roles,receipts = additional(root,False)
    path = root/NAME/"overlap.json"
    census = read(path)
    ensure(census["source"]==receipts and not census["cross"] and census["code"]==filehash(Path(__file__))
           and census["prior"]==filehash(root/"assessment"/PREVIOUS/"report.json"),"Unverified overlap check")
    choice,table = members(root,[PLAIN,OLD])
    paired = root/"assessment/paired-grid/grid53-v1"
    grid = read(paired/"roster.json")
    whole = paired/"whole/ALL/summary.json"
    ensure([r["source_id"] for r in choice]==read(whole)["parents"] and
           all(grid[k]==v for k,v in table.items()),"Different matched comparison")
    keep = {r["source_id"] for r in choice}
    ensure(not set(groups)&set(roles) and len(roles)==240 and keep<=set(roles),"Overlap with old panel")
    archives = {}
    for arm,(run,_) in METHOD.items():
        receipt = root/"assessment"/(AUDIT if run==PLAIN else ID)/run/"final.json"
        final = read(receipt)
        ensure(final["archived"] and final["name"]==run and final["cohort"]==receipts[run]["cohort"]
               and final["archive"]["input_manifest_sha256"]==receipts[run]["manifest"],"Receipt confusion")
        if check:
            with open_parent(root/"lab/exports"/(run+".zip")) as package:
                ensure(package.lineage==final["archive"] and not package.conditions["synthetic"]
                       and package.run_id==run,"Archive differs")
                approved = {(d["source_id"],d["origin"]):d["article_sha256"] for d in documents(package)}
                expected = {(sid,key):val for sid,sides in table["arms"][run]["identities"].items()
                            for key,val in sides.items()}
                ensure(approved==expected,"Eligibility does not match the archive")
        archives[run] = filehash(receipt)
        for sid in keep:
            pair = extra[arm][sid]
            identity = table["arms"][run]["identities"][sid]
            ensure([r["sha"] for r in pair]==[identity["human"],identity["generated"]],"Unverified G")
            slot[arm][sid] = pair
    for i in keep:
        role = roles[i]
        groups[i] = dict(intake="new",lang=role["lang"],quintile=role["quintile"],
                         role=role["role"],group=role["group"])
    inputs,new = bind(groups,slot)
    plan = dict(new,previous=filehash(root/EARLIER/"split.json"),cohorts=groups,archives=archives,
                seeds=prior["seeds"],external=prior["external"],not_in_intersection=sorted(set(roles)-keep),
                overlap=filehash(path),grid=filehash(whole),code=filehash(Path(__file__)))
    dest = root/NAME
    seal(dest/"split.json",plan)
    if check:
        seal(dest/"certified.json",dict(split=filehash(dest/"split.json"),
                                       prior=filehash(root/EARLIER/"archive-check.json")))
    ensure(read(dest/"certified.json")["split"]==filehash(dest/"split.json"),"Check full archives first")
    print("verified",len(groups),"common",len(keep),"roles",new["composition"],"seeds",prior["seeds"],flush=True)
    return inputs,plan


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("overlap","register"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"checks/paired-panel.lock"):
        if args.mode=="overlap":
            overlap(root)
        else:
            panel(root,True)
