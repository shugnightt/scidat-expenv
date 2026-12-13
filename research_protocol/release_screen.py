"""Census of shared spans, within-answer repetition and visible technical delimiters.

The census is diagnostic. It never writes to the input run, edits text, or changes
official participation. Candidate membership is frozen separately.
"""
import argparse
import os
from pathlib import Path
import re
import unicodedata

from pipeline.io import filehash, hexdigest, identifier, lock, read, safe_parts
from pipeline.segment_source import open_parent
from .independence import matches
from .panel import ensure
from .replication import seal, STUDY
from .writing import coverage, grams, repeats, stage_info, words

LEVELS = (10,15,20,25,30,40,50)
TAG = re.compile(r"<\s*/?\s*(?:think(?:ing)?|analysis|reasoning|thought|assistant|final)\s*>"
                 r"|<\|(?:endoftext|assistant|im_start|im_end|start_header_id)\|>",re.I)


def sequence_hits(a,b):
    spans, size = matches(a,b,min(LEVELS))
    ensure(size==coverage(b,a,min(LEVELS)), "Span union disagrees with cover")
    if spans and spans[0]["length"]>=50:
        ensure(coverage(b,a,50)==len({i for s in spans if s["length"]>=50
                                    for i in range(s["g"],s["g"]+s["length"])}),"Long-span coverage")
    return spans


def longest_repeat(seq):
    # Earliest occurrences maximize distance. For a fixed size require
    # non-overlap; use monotonicity in the size for exact binary search.
    if not repeats(seq,min(LEVELS)):
        return None
    lo,hi = min(LEVELS),len(seq)//2
    while 2*lo<=hi:
        if not repeats(seq,2*lo):
            hi=2*lo-1
            break
        lo*=2
    while lo<hi:
        mid = (lo+hi+1)//2
        if repeats(seq,mid):
            lo = mid
        else:
            hi = mid-1
    seen = {}
    for j,key in enumerate(grams(seq,lo)):
        first = seen.setdefault(key,j)
        if j-first>=lo:
            return dict(start=first,again=j,length=lo)
    raise ValueError("Missing duplicate")


def order(text, tokens, start, length):
    sp = list(re.finditer(r"[^\W_]+",unicodedata.normalize("NFKC",text).casefold()))
    ensure(len(sp)==len(tokens),"Incorrect tokenization")
    begin,end = sp[start].start(),sp[start+length-1].end()
    local = unicodedata.normalize("NFKC",text).casefold()
    return dict(word_index=start,begin=begin,end=end,
                surrounding_marks=[local[max(0,begin-3):begin],local[end:end+3]])


def profile(h,g,summary,delivered):
    human, answer = words(h),words(g)
    spans = sequence_hits(human,answer)
    repeat = longest_repeat(answer)
    left = words(summary) if summary is not None else []
    wire = words(delivered) if delivered is not None else []
    for span in spans:
        n = span["length"]
        if n<20:
            continue
        block = answer[span["g"]:span["g"]+n]
        span["human_offset"] = order(h,human,span["h"],n)
        span["answer_offset"] = order(g,answer,span["g"],n)
        for tag,seq in (("summary",left),("delivered",wire)):
            span[tag] = [i for i in range(len(seq)-n+1)
                         if seq[i]==block[0] and seq[i:i+n]==block]
    tags = {key:[m.start() for m in TAG.finditer(t or "")]
            for key,t in dict(h=h,summary=summary,delivered=delivered,g=g).items()}
    fraction = []
    for k in LEVELS:
        count = len({i for s in spans if s["length"]>=k for i in range(s["g"],s["g"]+s["length"])})
        fraction.append(count/len(answer))
    return dict(tags=tags,words_h=len(human),words_g=len(answer),copy=spans[0]["length"] if spans else 0,
                spans20=[s for s in spans if s["length"]>=20],fraction=fraction,
                repeat=repeat["length"] if repeat else 0,repeat_span=repeat,
                summary_available=summary is not None,wire_available=delivered is not None)


def totals(rows):
    result = {}
    for lang in ("all","ru","en"):
        sub = [v for v in rows.values() if lang=="all" or v["lang"]==lang]
        ensure(sub,"Empty language")
        summary = dict(n=len(sub),flagged={k:sum(bool(v["tags"][k]) for v in sub) for k in sub[0]["tags"]})
        for key in ("copy","repeat"):
            summary[key]=[sum(v[key]>=level for v in sub) for level in LEVELS]
        summary["rate"]=[sum(v["fraction"][i] for v in sub)/len(sub) for i in range(len(LEVELS))]
        summary["summary_available"]=sum(v["summary_available"] for v in sub)
        summary["wire_available"]=sum(v["wire_available"] for v in sub)
        result[lang] = summary
    return result


def census(root,name,plan,final):
    base = root/"lab/runs"/identifier(name)/"result"
    inputs = read(base/"input/manifest.json")["documents"]
    records = read(base/"cohort.json")
    by_id = {d["source_id"]:d for d in inputs}
    ensure(len(by_id)==len(records)==len(inputs) and set(by_id)=={d["source_id"] for d in records},
           "Wrong roster")
    rows = {}
    missed = {}
    for item in records:
        sid = item["source_id"]
        ensure(plan[sid]["lang"]==item["lang"]==by_id[sid]["lang"] and
               plan[sid]["sha256"]==by_id[sid]["sha256"]==item["source_sha256"],"Parent mismatch")
        if item["status"]!="ok":
            ensure(item["status"]=="excluded" and item["reason"],"Unknown status")
            missed[sid]=item["reason"]
            continue
        h,g = [base.joinpath(*safe_parts(item[k+"_path"])).read_bytes().decode() for k in ("source","article")]
        ensure(hexdigest(h.encode())==item["source_sha256"] and hexdigest(g.encode())==item["article_sha256"],
               "Corpus drift")
        summary = stage_info(base,sid,"summary")
        article = stage_info(base,sid,"article")
        if article:
            ensure(article[1]["normalized"]==g, "Response mismatch")
        a = summary[1]["normalized"] if summary else None
        b = article[0]["payload"]["messages"][-1]["content"] if article else None
        rows[sid] = dict(lang=item["lang"],role=plan[sid]["role"],source_sha256=item["source_sha256"],
                         article_sha256=item["article_sha256"],**profile(h,g,a,b))
    hashes = {k:filehash(base/k) for k in ("cohort.json","input/manifest.json","conditions.json")}
    lineage = None
    if final:
        with open_parent(root/"lab/exports"/(name+".zip")) as parent:
            ensure(parent.run_id==name and not parent.conditions["synthetic"] and
                   all(parent.files[k]["sha256"]==v for k,v in hashes.items()),"Archive identity")
            lineage = parent.lineage
    return dict(input=hashes,archive=lineage,missed=missed,rows=rows,summary=totals(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("id")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--archives",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    schedule = root/"checks"/(STUDY+".json")
    plan = read(schedule)["roles"]
    output = root/"assessment/release-screen"/identifier(args.id)
    ensure(len(set(args.names))==len(args.names),"Duplicate arm")
    with lock(output/".lock"):
        results = {}
        for name in args.names:
            record = census(root,name,plan,args.archives)
            path = output/(name+".json")
            seal(path,record)
            results[name]=filehash(path)
            for lang,counts in record["summary"].items():
                print(name,lang,counts["n"],"shared",counts["copy"],"repeated",counts["repeat"],
                      "tags",counts["flagged"],flush=True)
            print("review",name,[(k,v["copy"],v["repeat"],v["role"]) for k,v in record["rows"].items()
                  if v["copy"]>=20 or v["repeat"]>=50 or any(v["tags"].values())],flush=True)
        seal(output/"receipt.json",dict(files=results,levels=list(LEVELS),plan=filehash(schedule),
                                       implementation=filehash(Path(__file__)),final=args.archives))


if __name__=="__main__":
    main()
