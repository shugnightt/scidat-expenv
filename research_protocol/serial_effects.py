"""V57. Count all deliveries, then compare the real joint with matched sentence boundaries."""
import argparse
from collections import Counter
from contextlib import ExitStack
from math import sqrt
import os
from pathlib import Path
import re
import statistics

import numpy as np

from generation.originality import words
from measurement.bootstrap import draws_for, REPEATS, BOOTSTRAP_SEED
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from pipeline.segment_source import open_parent
from .edition_effects import REPEAT, delivery, resolve
from .fragment_audit import read_units
from .replication import ensure, seal
from .serial import NAME, PARENT
from .serial_audit import ID
from .writing import coverage

ORDER = [PARENT,REPEAT,NAME]
REPORT = "serial-effects-57-v1"
WINDOW = 80
MARKERS = re.compile(r"\b(?:to be continued|the (?:next|second|first|previous) part|"
                     r"part (?:two|ii|2)|continuation of|continuing (?:from|the)|"
                     r"(?:перв|предыдущ|следующ|втор)\w+ част\w*|продолжение следует|"
                     r"продолжая (?:обсуждение|рассмотрение)|часть (?:вторая|ii|2))\b",re.I)


def local(tokens,j,w=WINDOW):
    if not w<=j<=len(tokens)-w:
        return None
    x,y = tokens[j-w:j],tokens[j:j+w]
    a,b = Counter(x),Counter(y)
    denom = sqrt(sum(i*i for i in a.values())*sum(i*i for i in b.values()))
    return dict(pos=j,rel=j/len(tokens),cosine=sum(a[i]*b[i] for i in a)/denom,
                jaccard=len(a.keys()&b.keys())/len(a.keys()|b.keys()),
                repeated5=coverage(y,x,5)/w)


def actual(text,offset):
    ensure(0<offset<len(text)-1 and text[offset]==" " and not text[offset-1].isspace()
           and not text[offset+1].isspace(),"Invalid continuation location")
    a,b = words(text[:offset]),words(text[offset+1:])
    ensure(a+b==words(text),"Boundary inside word")
    return len(a),dict(first=len(a),last=len(b),relative=len(a)/len(a+b),
                       echo10=coverage(b,a,10),echo50=coverage(b,a,50),
                       marked=bool(MARKERS.search(text[max(0,offset-300):offset+300])),
                       previous_stop=text[offset-1] in ".?!…»”'\"。)")


def natural(tokens,units):
    if units is None:
        return None
    if tuple(x for sentence in units for x in sentence)!=tokens:
        return None
    return sorted(set(np.cumsum([len(u) for u in units[:-1]]).tolist())-{0,len(tokens)})


def matched(tokens,ends,target,exclude=None,w=WINDOW):
    if ends is None:
        return None
    choices = [p for p in ends if w<=p<=len(tokens)-w and (exclude is None or abs(exclude-p)>=2*w)]
    if not choices:
        return None
    return local(tokens,min(choices,key=lambda p:(abs(p-target*len(tokens)),p)),w)


def evaluate(root,final):
    base = {n:root/"lab/runs"/n/"result" for n in ORDER}
    proof = root/"assessment"/ID/("final.json" if final else "preliminary.json")
    audit = read(proof)
    roster = {r["source_id"]:r for r in read(base[NAME]/"input/manifest.json")["documents"]}
    cohorts = {n:{r["source_id"]:r for r in read(b/"cohort.json")} for n,b in base.items()}
    ensure(audit["cohort"]==filehash(base[NAME]/"cohort.json") and len(roster)==120
           and audit["answers"].keys()==roster.keys() and all(v.keys()==roster.keys() for v in cohorts.values()),
           "Assignment drift")
    rows,joins,archives = {},{},{}
    with ExitStack() as stack:
        readers = {}
        for n in ORDER:
            if final:
                p = stack.enter_context(open_parent(root/"lab/exports"/(n+".zip")))
                ensure(p.run_id==n and not p.conditions["synthetic"] and
                       p.files["cohort.json"]["sha256"]==filehash(base[n]/"cohort.json") and
                       p.lineage["input_manifest_sha256"]==filehash(base[NAME]/"input/manifest.json"),
                       "Missing archive link")
                archives[n] = p.lineage
                method,readers[n] = read_units(p)
                ensure(n==PARENT or method==ref,"Changed sentence method")
                ref = method
        for sid,doc in sorted(roster.items()):
            a = audit["answers"][sid]
            c = cohorts[NAME][sid]
            h = base[NAME].joinpath(*safe_parts(c["source_path"])).read_bytes().decode()
            ensure(hexdigest(h.encode())==doc["sha256"],"Different parent")
            row = dict(lang=doc["lang"],quintile=doc["quintile"],reason=c["reason"],outputs={})
            tokens,ends = {},{}
            for n in ORDER:
                r = cohorts[n][sid]
                ensure(r["source_sha256"]==doc["sha256"] and r["duplicate_group"]==doc["duplicate_group"]
                       and r["lang"]==doc["lang"],"Different task")
                if r["status"]!="ok":
                    ensure(n==NAME and bool(r["reason"]),"Missing control")
                    continue
                text = base[n].joinpath(*safe_parts(r["article_path"])).read_bytes().decode()
                profile = delivery(text,h)
                ensure(profile["sha"]==r["article_sha256"],"Changed G")
                profile["markers"] = bool(MARKERS.search(text))
                row["outputs"][n] = profile
                tokens[n] = words(text)
                if final:
                    ends[n] = natural(tokens[n],readers[n](text))
                if n==NAME:
                    ensure(a["article"]==profile["sha"] and a["boundary"]==r["article_meta"]["boundary"],
                           "Incorrect continuation")
                    cut,row["turn"] = actual(text,a["boundary"])
            rows[sid] = row
            if final and NAME in tokens:
                fraction = row["turn"]["relative"]
                other = .25 if fraction>=.5 else .75
                joins[sid] = dict(real=local(tokens[NAME],cut),
                                  other=matched(tokens[NAME],ends[NAME],other,cut),
                                  first=matched(tokens[PARENT],ends[PARENT],fraction),
                                  second=matched(tokens[REPEAT],ends[REPEAT],fraction),
                                  recognized=None if ends[NAME] is None else cut in ends[NAME],
                                  mapped=[ends[n] is not None for n in ORDER])
    return dict(code=filehash(Path(__file__)),proof=filehash(proof),archives=archives,rows=rows,joins=joins)


def report(result,lang):
    rows = {k:v for k,v in result["rows"].items() if lang=="ALL" or lang==v["lang"]}
    totals = {}
    for n in ORDER:
        d = [v["outputs"][n] for v in rows.values() if n in v["outputs"]]
        totals[n] = dict(n=len(d),length=statistics.median(r["length"] for r in d) if d else None,
                         from_h=statistics.mean(r["from_h"] for r in d) if d else None,
                         **{k:sum(bool(r[k]) for r in d) for k in ("short","markers","signals","repeat50")})
    turns = [r["turn"] for r in rows.values() if "turn" in r]
    stats = dict(assigned=len(rows),scores=totals,turns=len(turns),
                 location=np.quantile([t["relative"] for t in turns],[.1,.5,.9]).tolist() if turns else [],
                 **{k:sum(bool(t[k]) for t in turns) for k in ("echo10","echo50","marked","previous_stop")})
    if not result["joins"]:
        return stats
    joins = {k:v for k,v in result["joins"].items() if k in rows}
    keys = ("real","other","first","second")
    ids = sorted(k for k,v in joins.items() if all(v[n] is not None for n in keys))
    stats.update(matched=len(ids),available={k:sum(j[k] is not None for j in joins.values()) for k in keys},
                 mapped=sum(all(j["mapped"]) for j in joins.values()),
                 recognized=sum(j["recognized"] is True for j in joins.values()))
    if ids:
        counts = draws_for([rows[k] for k in ids],REPEATS,BOOTSTRAP_SEED)
        for label in ("cosine","jaccard","repeated5","rel"):
            m = np.array([[joins[i][key][label] for key in keys] for i in ids])
            diff = m[:,0,None]-m[:,1:]
            draws = counts@diff/len(ids)
            stats[label] = dict(means=m.mean(axis=0).tolist(),difference=diff.mean(axis=0).tolist(),
                                limits=np.quantile(draws,[.025,.975],axis=0).T.tolist())
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("preliminary","final","whole","segments"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    dest = root/"assessment"/REPORT
    with lock(dest/".lock"):
        if args.mode in ("whole","segments"):
            resolve(root,args.mode,study="grid57-v1",order=ORDER,report=REPORT)
        else:
            result = evaluate(root,args.mode=="final")
            if args.mode=="final" and (dest/"preliminary.json").exists():
                ensure(result["rows"]==read(dest/"preliminary.json")["rows"],"Changed evidence")
            result["scope"] = {lang:report(result,lang) for lang in ("ALL","ru","en")}
            seal(dest/(args.mode+".json"),result)
            for lang,data in result["scope"].items():
                print(lang,data)
