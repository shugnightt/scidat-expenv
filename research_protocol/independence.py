"""Census of exact overlaps on admitted replies, including those before language balancing."""
import argparse
from collections import Counter, defaultdict
import math
import os
from pathlib import Path
import statistics

from pipeline.io import filehash, hexdigest, identifier, lock, read, safe_parts
from pipeline.segment_source import open_parent
from .panel import ensure
from .replication import seal
from .writing import stats, words, grams


def matches(h,g,k=50):
    starts = defaultdict(list)
    for j,key in enumerate(grams(h,k)):
        starts[key].append(j)
    intervals = []
    coverage = set()
    for i,block in enumerate(grams(g,k)):
        for j in starts.get(block,()):
            if i and j and g[i-1]==h[j-1]:
                continue
            n=k
            while i+n<len(g) and j+n<len(h) and h[j+n]==g[i+n]:
                n+=1
            intervals.append(dict(length=n,h=j,g=i))
            coverage.update(range(i,i+n))
    return sorted(intervals,key=lambda s:-s["length"]),len(coverage)


def read_arm(root,run,final=False):
    base = root/"lab/runs"/identifier(run)/"result"
    idx = read(base/"input/manifest.json")["documents"]
    records = {r["source_id"]:r for r in read(base/"cohort.json")}
    ensure(len(records)==len(idx) and set(records)=={d["source_id"] for d in idx},"Input inventory")
    metadata = dict(cohort=filehash(base/"cohort.json"),input=filehash(base/"input/manifest.json"),n=len(idx))
    if final:
        with open_parent(root/"lab/exports"/(run+".zip")) as parent:
            ensure(parent.run_id==run and not parent.conditions["synthetic"] and
                   parent.files["cohort.json"]["sha256"]==metadata["cohort"] and
                   parent.files["input/manifest.json"]["sha256"]==metadata["input"],"Source archive")
            metadata["archive"] = parent.lineage
    data = {}
    for d in idx:
        sid = d["source_id"]
        row = records[sid]
        if row["status"]!="ok":
            ensure(row["status"]=="excluded" and row["reason"],"Unknown membership")
            continue
        ensure(row["article_meta"]["finish_reason"]=="stop" and d["lang"]==row["lang"]
               and d["sha256"]==row["source_sha256"],"Incomplete pair")
        h,g = [base.joinpath(*safe_parts(row[p+"_path"])).read_bytes().decode() for p in ("source","article")]
        ensure(hexdigest(h.encode())==d["sha256"] and hexdigest(g.encode())==row["article_sha256"],"Pair drift")
        info=stats(g,h)
        intervals,n = matches(words(h),words(g))
        ensure(n==info["copy50"],"Non-overlap check")
        data[sid] = dict(lang=d["lang"],quintile=d["quintile"],h=d["sha256"],g=row["article_sha256"],
                         exact_spans=intervals, **info)
    return data,metadata


def describe(rows):
    if not rows:
        return None
    cover = [r["g_from_h_10"] for r in rows]
    return dict(n=len(rows),median=statistics.median(cover),mean=statistics.mean(cover),maximum=max(cover),
                copy50=sum(bool(r["copy50"]) for r in rows),repeat50=sum(r["repeat50"] for r in rows),
                above={str(v):sum(n>=v for n in cover) for v in (.1,.2,.3)},
                char_ratio=statistics.median(r["char_ratio"] for r in rows))


def delta(x,y):
    d = [a-b for a,b in zip(x,y,strict=True)]
    signs = Counter((n>0)-(n<0) for n in d)
    w,l = signs[1],signs[-1]
    p = min(1.0, sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l)*2)
    return dict(less_in_second=w,more_in_second=l,equal=signs[0],p_two_sided=p,
                mean_reduction=statistics.mean(d),median_reduction=statistics.median(d))


def run(root,study,names,final):
    out = root/"assessment/independence"/identifier(study)
    report = dict(code=filehash(Path(__file__)),kernel=filehash(Path(__file__).with_name("writing.py")),
                  arms={},paired={},final=final)
    controls = {}
    for name in names:
        rows,meta = read_arm(root,name,final)
        for sid,r in rows.items():
            ensure(controls.setdefault(sid,r["h"])==r["h"],"Source changed")
        group = dict(meta=meta,rows=rows,scopes={})
        for lg in ("all","ru","en"):
            by = [r for r in rows.values() if lg=="all" or r["lang"]==lg]
            group["scopes"][lg] = describe(by)
        print(name,group["scopes"]["all"],flush=True)
        for previous,prior in report["arms"].items():
            ensure(prior["meta"]["input"]==meta["input"],"Compare arms on the same assigned panel")
            matched = sorted(set(prior["rows"])&set(rows))
            labels = {}
            for lg in ("all","ru","en"):
                ids = [sid for sid in matched if lg=="all" or rows[sid]["lang"]==lg]
                if not ids:
                    continue
                labels[lg]={}
                for key in ("g_from_h_10","copy_any_50","char_distance"):
                    def get(r):
                        if key=="copy_any_50":
                            return int(r["copy50"]>0)
                        if key=="char_distance":
                            return abs(math.log(r["char_ratio"]))
                        return r[key]
                    labels[lg][key]=delta([get(prior["rows"][sid]) for sid in ids],[get(rows[sid]) for sid in ids])
            report["paired"][previous+"->"+name] = dict(ids=matched,scopes=labels)
            print(previous,"->",name,labels.get("all",{}).get("g_from_h_10"),flush=True)
        report["arms"][name]=group
    seal(out/"summary.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("study")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--archives",action="store_true")
    args=parser.parse_args()
    ensure(len(args.names)==len(set(args.names)),"Duplicate arm")
    os.umask(0o077)
    r=args.root.resolve(strict=True)
    with lock(r/"assessment/independence"/identifier(args.study)/".lock"):
        run(r,args.study,args.names,args.archives)
