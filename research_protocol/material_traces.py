"""Exact lexical traces from originals through working notes to new texts."""
import argparse
from collections import Counter
from itertools import combinations
import os
from pathlib import Path
import re
import statistics
import unicodedata

from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from .discovery_reading import MODES, source
from .independence import delta
from .prospective import audit, AUDIT
from .replication import seal, ensure
from .writing import stage_info

ID = "material-traces-44-v1"
FAMILIES = ("repeat", "number", "year", "name_year", "reference")
KEYS = ("brief", "written", "through", "unseen", "density", "other", "effective")


def lex(text):
    return re.findall(r"[^\W\d_]+|\d+", unicodedata.normalize("NFKC", text))


def surfaces(tokens, support):
    """Use a frozen H-only document frequency per language to define uncommon forms."""
    t = [w.casefold() for w in tokens]
    rare = {i:w for i,w in enumerate(t) if len(w)>=4 and w.isalpha() and 1<=support.get(w,0)<=6}
    repeated = {w for w,n in Counter(rare.values()).items() if n>=2}
    numbers = {i:v for i,v in enumerate(t) if v.isdecimal() and len(v)>=2}
    years = {i:v for i,v in numbers.items() if len(v)==4 and 1800<=int(v)<=2099}
    def near(i,r):
        return range(max(0,i-r),min(len(t),i+r+1))
    names = {(t[j],v) for i,v in years.items() for j in near(i,3)
             if len(t[j])>=3 and t[j].isalpha() and tokens[j].istitle()}
    links = {(rare[j],v) for i,v in numbers.items() for j in near(i,10) if j in rare}
    return dict(repeat=repeated, number=set(numbers.values()), year=set(years.values()),
                name_year=names, reference=links)


def ratio(num, den):
    return num/den if den else None


def flow(h,s,g,alternates,n):
    """None G means no article. Empty set G means a real article without this signal."""
    count = len(h)
    held = len(h & s)
    fields = dict(h=count,s=len(s),hs=held,brief=ratio(held,count))
    if g is None:
        return dict(fields, effective=ratio(0,count))
    other = statistics.mean([v for a in alternates if (v:=ratio(len(g & a),len(a))) is not None]) \
        if any(alternates) else None
    return dict(fields, g=len(g), hg=len(h & g), hsg=len(h & s & g), sg=len(s & g),
                g_unseen=len(g-(s|h)), written=ratio(len(h & g),count),
                through=ratio(len(h & s & g),count), effective=ratio(len(h & s & g),count),
                unseen=ratio(len(g-(h|s)),len(g)), density=ratio(len(g)*1000,n), other=other)


def summaries(ids, records):
    result = {}
    for family in FAMILIES:
        fields = {}
        for k in (*KEYS,"h","s","g","hs","hg","hsg","g_unseen"):
            values = [v for i in ids if (v:=records[i][family].get(k)) is not None]
            fields[k] = dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values)) \
                if values else dict(n=0)
        result[family] = fields
    return result


def compare(ids, first, second):
    results = {}
    for family in FAMILIES:
        results[family] = {}
        for k in KEYS:
            diffs = [(x,y) for i in ids if (x:=first[i][family].get(k)) is not None
                     and (y:=second[i][family].get(k)) is not None]
            results[family][k] = dict(n=len(diffs),**delta(*zip(*diffs,strict=True))) if diffs else dict(n=0)
    return results


def profile(docs, texts):
    freq = {}
    for lang in ("ru","en"):
        values = [texts[i] for i,d in docs.items() if d["lang"]==lang]
        ensure(len(values)==60, "Development roster required")
        freq[lang] = Counter(w for words in values for w in {v.casefold() for v in words})
    cache = {i:surfaces(words,freq[docs[i]["lang"]]) for i,words in texts.items()}
    return freq,cache


def scan(root,mode,common,book,expected):
    name,docs,pairs,lost,proof = source(root,mode)
    ensure(not expected or expected==docs,"Roster drift")
    base = root/"lab/runs"/name/"result"
    cohort = {d["source_id"]:d for d in read(base/"cohort.json")}
    if not book:
        texts = {}
        for i,d in docs.items():
            raw = base.joinpath(*safe_parts(cohort[i]["source_path"])).read_bytes()
            ensure(hexdigest(raw)==d["sha256"],"Source mismatch")
            texts[i]=lex(raw.decode())
        book["freq"],book["cache"] = profile(docs,texts)
    if not expected:
        common.update(docs)
    common.intersection_update(pairs)
    records = {}
    for i,d in docs.items():
        lg,q = d["lang"],d["quintile"]
        s = stage_info(base,i,"summary")[1]
        notes = lex(s["normalized"])
        seen = surfaces(notes,book["freq"][lg])
        group = [j for j,t in docs.items() if j!=i and (t["lang"],t["quintile"])==(lg,q)]
        ensure(len(group)==11,"Incomplete comparison group")
        body = lex(pairs[i][1]) if i in pairs else []
        written = surfaces(body,book["freq"][lg]) if i in pairs else {}
        records[i]=dict(lang=lg,quintile=q,exclusion=lost.get(i),n_s=len(notes),n_g=len(body))
        for f in FAMILIES:
            records[i][f] = flow(book["cache"][i][f],seen[f],written.get(f),
                                 [book["cache"][j][f] for j in group],len(body))
    return docs,name,dict(parent=proof,rows=records,lost=dict(Counter(lost.values())))


def report(root):
    book,arms,docs = {},{},{}
    shared = set()
    for mode in MODES:
        docs,name,arm = scan(root,mode,shared,book,docs)
        arms[name] = arm
    assigned = set(docs)
    result = dict(study=ID,arms=arms,shared=sorted(shared),code=filehash(Path(__file__)),results={})
    for group,ids in (("assigned",assigned),("common",shared)):
        for lang in ("all","ru","en"):
            sel = sorted(i for i in ids if lang=="all" or docs[i]["lang"]==lang)
            scope = result["results"][group+"-"+lang] = dict(n=len(sel), summaries={}, paired={})
            for name,d in arms.items():
                values = summaries(sel,d["rows"])
                scope["summaries"][name] = values
                if lang=="all":
                    print(group,name,len(sel),[(v,round(values[v]["effective"].get("mean",-1),5))
                          for v in FAMILIES],flush=True)
            for x,y in combinations(arms,2):
                scope["paired"][x+"/"+y] = compare(sel,arms[x]["rows"],arms[y]["rows"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--archives",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    target = root/"assessment"/ID
    os.umask(0o077)
    with lock(target/".lock"):
        data = report(root)
        seal(target/"summary.json",data)
        if args.archives:
            proof = {}
            for mode in MODES:
                cert = audit(root,mode,True)
                name = cert["name"]
                path = root/"assessment"/AUDIT/name/"final.json"
                ensure(read(path)==cert,"Archived audit changed")
                del cert["archive"]
                cert["archived"]=False
                ensure(data["arms"][name]["parent"]==digest(cert),"Unlinked reading")
                proof[name] = filehash(path)
            seal(target/"final.json",dict(summary=filehash(target/"summary.json"),proof=proof))


if __name__=="__main__":
    main()
