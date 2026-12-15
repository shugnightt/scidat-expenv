"""Private, blinded, sequential audit of numerical claims."""
import argparse
from collections import Counter
import os
from pathlib import Path
import re
import sys
import unicodedata

from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, write_bytes
from .discovery_reading import MODES, source
from .prospective import audit, AUDIT
from .replication import seal, ensure
from .writing import stage_info

ID = "claim-context-44-v1"
PACKS = "ABC"
PHASES = "GSH"
ROLES = "OQREDNU"
SUPPORT = "FPMCU"
FIND = re.compile(r"\d{2,}")


def rank(tag,*fields):
    return digest([ID,tag,*fields])


def positions(article):
    return list(FIND.finditer(unicodedata.normalize("NFKC",article)))


def proposition(article):
    text = unicodedata.normalize("NFKC",article)
    occurrence = min(positions(text),key=lambda match:rank("offset",hexdigest(article.encode()),match.start()))
    i,j = occurrence.span()
    start,stop = max(0,i-520),min(len(text),j+520)
    snippet = text[start:i]+"⟦"+text[i:j]+"⟧"+text[j:stop]
    return dict(i=i,j=j,start=start,end=stop,span=occurrence.group(),passage=snippet)


def assign(docs,articles):
    ensure(len(articles)==len(PACKS),"Expected three arms")
    common = set.intersection(*(set(arm) for arm in articles.values()))
    with_positions = {i for i in common if all(positions(a[i][1]) for a in articles.values())}
    strata = {}
    packets = {p:[] for p in PACKS}
    for lang in ("ru","en"):
        for q in range(1,6):
            pool = {i for i,v in docs.items() if (v["lang"],v["quintile"])==(lang,q)}
            candidates = pool & with_positions
            group = strata[lang+str(q)] = dict(n=len(pool),common=len(pool & common),eligible=len(candidates))
            if not candidates:
                continue
            sid = min(candidates,key=lambda s:rank("parent",s))
            group["sid"] = sid
            order = sorted(articles,key=lambda name:rank("arm",sid,name))
            for p,name in zip(PACKS,order,strict=True):
                packets[p].append((sid,name))
    key = {}
    for p,values in packets.items():
        for j,(sid,name) in enumerate(sorted(values,key=lambda v:rank("display",p,*v)),1):
            key[p+str(j).zfill(2)] = dict(sid=sid,name=name)
    return strata,key


def blocks(text,width=360):
    """Use literal substrings. Rendering inter-block breaks adds no interpretation."""
    out = []
    while text:
        end = len(text)
        if end>width:
            sep = text.rfind(" ",width//2,width)
            end = sep+1 if sep>=0 else width
        out.append(text[:end])
        text = text[end:]
    return out


def blueprint(root):
    articles,proof,roster = {},{},{}
    for mode in MODES:
        name,docs,values,lost,receipt = source(root,mode)
        ensure(not roster or docs==roster,"Different manifest")
        roster = docs
        proof[name] = dict(digest=receipt,lost=lost)
        articles[name] = values
    strata,key = assign(roster,articles)
    ensure(tuple(sum(s[k] for s in strata.values()) for k in ("n","common","eligible"))==(120,107,65),
           "Wrong panel")
    cards = {}
    for card,item in key.items():
        sid,name = item["sid"],item["name"]
        h,g = articles[name][sid]
        req,ans = stage_info(root/"lab/runs"/name/"result",sid,"article")
        messages = req["payload"]["messages"]
        ensure(g==ans["normalized"] and [t["role"] for t in messages]==["system","user"],"Writer input")
        target = proposition(g)
        item.update(target=target,h=hexdigest(h.encode()),g=hexdigest(g.encode()),wire=digest(req["payload"]))
        cards[card] = dict(G=[target["passage"]],
                           S=[chunk for m in messages for chunk in blocks(m["role"]+"\n"+m["content"])],
                           H=blocks(h))
    return dict(id=ID,code=filehash(Path(__file__)),parents=proof,strata=strata,key=key,cards=cards)


def present(plan,phase,pack):
    """Indent every line as inert preformatted Markdown, including embedded newlines."""
    lines = ["# "+pack+" / "+phase]
    for card,phases in plan["cards"].items():
        if card[0]!=pack:
            continue
        lines.extend(["","## "+card,""])
        for j,chunk in enumerate(phases[phase],1):
            for line in (str(j)+" | "+chunk).splitlines():
                lines.append("    "+line)
    return ("\n".join(lines)+"\n").encode()


def packet(target,plan,phase,create=False):
    hashes = {}
    for p in PACKS:
        path = target/(p+"-"+phase+".md")
        data = present(plan,phase,p)
        if create and not path.exists():
            write_bytes(path,data)
        ensure(path.read_bytes()==data, "Card mismatch")
        hashes[p] = filehash(path)
    return hashes


def parse(text,plan,phase,rater,first=None):
    rows = {}
    expected = {k for k in plan["cards"] if k[0]==rater[0]}
    for line in text.splitlines():
        if not line.strip():
            continue
        key,label,refs,note = line.strip().split(maxsplit=3)
        ensure(key in expected and key not in rows and len(label)==1 and note.strip(),"Invalid ballot row")
        loc = [] if refs=="-" else [int(s) for s in refs.split(",")]
        chunks = plan["cards"][key][phase]
        ensure(all(1<=n<=len(chunks) for n in loc),"Invalid block index")
        if phase=="G":
            ensure(label in ROLES+"?","Unknown role")
        else:
            applies = first[key]["label"] not in "NU?"
            ensure(label=="?" or (label in SUPPORT if applies else label=="X"),"Inconsistent support label")
            ensure(loc or label not in "FPC","Evidence locator missing")
        rows[key] = dict(label=label,blocks=loc,note=note,evidence=[chunks[n-1] for n in loc])
    ensure(set(rows)==expected,"Incomplete ballot")
    return rows

def response(target,plan,phase,rater,raw=None):
    first = None if phase=="G" else read(target/("G-"+rater+".json"))["rows"]
    path = target/(phase+"-"+rater+".json")
    if raw is None:
        raw = read(path)["response"]
    result = dict(phase=phase,rater=rater,packet=filehash(target/(rater[0]+"-"+phase+".md")),
                  response=raw, rows=parse(raw,plan,phase,rater,first))
    seal(path,result)
    return result["rows"]


def complete(target,plan,phase,create=False):
    data = {}
    previous = filehash(target/"private.json")
    for step in PHASES:
        files = packet(target,plan,step)
        for p in PACKS:
            for n in "12":
                r = p+n
                rows = response(target,plan,step,r)
                files[r] = filehash(target/(step+"-"+r+".json"))
                for card,row in rows.items():
                    data.setdefault(card,{}).setdefault(n,{})[step] = row["label"]
        sealpath = target/(step+"-sealed.json")
        ensure(sealpath.exists() or (step==phase and create),"Unsealed phase")
        seal(sealpath,dict(phase=step,previous=previous,files=files))
        previous = filehash(sealpath)
        if step==phase:
            break
    return data


def agreement(pairs):
    valid = [(a,b) for a,b in pairs if "?" not in (a,b)]
    a,b = (Counter(pair[i] for pair in valid) for i in (0,1))
    n = len(valid)
    agree = sum(x==y for x,y in valid)
    expected = sum(a[x]*b[x] for x in a)
    kappa = (agree*n-expected)/(n*n-expected) if expected<n*n else None
    return dict(n=n,agree=agree,kappa=kappa,counts=dict(Counter(x+y for x,y in valid)))


def event(rating):
    if rating["G"]=="?" or rating["S"]=="?":
        return "?"
    return "1" if rating["G"] in "OQ" and rating["S"] in "MC" else "0"


def summarize(records):
    roles = tuple(PHASES)+("event",)
    states = [{v:[event(r) if v=="event" else r[v] for r in (item["1"],item["2"])] for v in roles}
              for item in records]
    joint = [r for r in states if all(v in "OQ" for v in r["G"])]
    scores = [r["event"] for r in states]
    return dict(n=len(records),joint=len(joint),lower=scores.count(["1","1"]),
                upper=sum("0" not in p for p in scores),
                agreement={v:agreement([r[v] for r in states]) for v in roles},
                labels=[{v:dict(Counter(r[v][i] for r in states)) for v in roles} for i in (0,1)],
                factual=dict(Counter("".join(r["S"])+"-"+"".join(r["H"]) for r in joint)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("step",choices=("prepare","ballot","close","verify"))
    parser.add_argument("phase",nargs="?",choices=list(PHASES))
    parser.add_argument("rater",nargs="?",choices=[p+n for p in PACKS for n in "12"])
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    target = root/"reviews"/ID
    os.umask(0o077)
    with lock(target/".lock"):
        path = target/"private.json"
        if args.step=="prepare":
            plan = blueprint(root)
            seal(path,plan)
            packet(target,plan,"G",True)
            print(filehash(path))
            print({k:v["eligible"] for k,v in plan["strata"].items()})
            return
        plan = read(path)
        ensure(plan["code"]==filehash(Path(__file__)),"Card program changed")
        if args.step=="verify":
            labels = complete(target,plan,"H")
            ensure(plan==blueprint(root),"Panel mismatch")
            proofs = {}
            for mode in MODES:
                cert = audit(root,mode,True)
                name = cert["name"]
                receipt = root/"assessment"/AUDIT/name/"final.json"
                ensure(cert==read(receipt),"Missing archive linkage")
                proofs[name] = filehash(receipt)
            summary = dict(all=summarize(list(labels.values())),proof=proofs,
                           seal=filehash(target/"H-sealed.json"),arms={})
            for name in proofs:
                ids = [k for k,d in plan["key"].items() if d["name"]==name]
                summary["arms"][name] = summarize([labels[k] for k in ids])
            seal(target/"final.json",summary)
            print(filehash(target/"final.json"))
            return
        phase = args.phase
        i = PHASES.index(phase)
        if i:
            complete(target,plan,PHASES[i-1])
        packet(target,plan,phase)
        if args.step=="ballot":
            ensure(args.rater and not (target/(phase+"-sealed.json")).exists(),"Closed stage")
            response(target,plan,phase,args.rater,sys.stdin.read())
            print(phase,args.rater,filehash(target/(phase+"-"+args.rater+".json")))
            return
        complete(target,plan,phase,True)
        print(phase,filehash(target/(phase+"-sealed.json")))
        if phase!="H":
            packet(target,plan,PHASES[i+1],True)


if __name__=="__main__":
    main()
