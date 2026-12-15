"""Trace passage-level agreement on all assignments, reading only verified archives."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import os
from pathlib import Path
import statistics

from generation.originality import VERSION, covered, path_positions, screen, sentences, words
from generation.passages import address, checked_spans
from generation.records import digest
from pipeline.io import hexdigest, lock
from pipeline.segment_source import open_parent
from .delivery_check import PANELS
from .extract_plan import EXTRACT
from .replication import CONTROL, FRESH, ensure, seal
from .writing import coverage, words as reference

ID = "passage-census-55-v1"
PLANS = dict(PANELS, history=(260,(CONTROL,FRESH)))
LENGTHS = (4,5,8,10,12,15,20,30,50)


def plain(data):
    return json.loads(json.dumps(data,ensure_ascii=False,allow_nan=False))


def read_units(parent):
    methods = {parent.json(path)["method_sha256"] for path in parent.files
               if path.startswith("sentence-boundaries/") and path.endswith(".json")}
    ensure(len(methods)==1,"Ambiguous boundary method")
    method = next(iter(methods))

    def get(body):
        name = "sentence-boundaries/"+address(method,body)
        if name not in parent.files:
            return None
        return sentences(body,checked_spans(body,name,parent.json(name)))
    return method,get


def records(parent):
    paths = defaultdict(list)
    for path in parent.files:
        if "/documents/" in path and (path.startswith("generation/") or path.startswith("provenance/")):
            parts = path.split("/")
            if len(parts)>=5 and parts[-5:-3]==["generation","documents"]:
                paths[parts[-3],parts[-2]].append(path)

    def validated(path):
        envelope = parent.json(path)
        ensure(envelope["sha256"]==digest(envelope["record"]),"Corrupt generation record")
        return envelope["record"]

    def get(sid,stage):
        entries = paths.get((hexdigest(sid.encode()),stage),[])
        if not entries:
            return None
        keys = [p for p in entries if p.endswith("/request.json")]
        attempts = sorted(p for p in entries if p.rsplit("/",1)[1].startswith("attempt-")
                          and p.endswith(".json"))
        origins = {p.rsplit("/",1)[0]+"/" for p in attempts}
        ensure(len(origins)==1,"Missing or competing response histories")
        base = origins.pop()
        source_key = base+"request.json"
        ensure(source_key in keys and len(entries)==len(keys)+len(attempts),"Incomplete history")
        req = validated(source_key)
        if len(keys)>1:
            # reuse() stores the new stage signature but makes no new model call.
            # The original call carries its own snapshot-dependent stage signature.
            current = "generation/documents/"+hexdigest(sid.encode())+"/"+stage+"/request.json"
            ensure(len(keys)==2 and current in keys and base.startswith("provenance/"),
                   "Unexpected duplicate request")
            local = validated(current)
            ensure(all(local[k]==req[k] for k in ("source_id","stage","payload")),
                   "Different request in inherited stage")
        last = validated(attempts[-1])
        ensure(req["source_id"]==sid and req["stage"]==stage and last["state"]=="succeeded"
               and last["stage_sha256"]==req["stage_sha256"],"Invalid stage")
        reply = last["response"]
        ensure(" ".join(reply["raw"].split())==reply["normalized"],"Changed normalization")
        msg = req["payload"]["messages"][-1]
        ensure(msg["role"]=="user","Expected last user message")
        stamp = dict(inherited=base.startswith("provenance/"),request=digest(req["payload"]),
                     response=digest(reply),attempts=len(attempts),finish=reply["meta"]["finish_reason"])
        return msg["content"],reply,stamp
    return get


def comparison(h,g,hunits,gunits=None):
    if not g:
        return None
    r = screen(h,g,hunits or (),gunits or ())
    r["available"] = [hunits is not None,gunits is not None]
    r["coverage"] = {str(n):covered(r["runs"],n) for n in LENGTHS}
    for size in (8,10,50):
        ensure(r["coverage"][str(size)]==coverage(g,h,size),"Reference coverage disagrees")
    return r


def rotation(meta):
    strata = defaultdict(list)
    for sid,doc in meta.items():
        strata[doc["lang"],doc["quintile"]].append(sid)
    rotated = {}
    for group in strata.values():
        ids = sorted(group,key=lambda sid:digest([ID,"rotation",sid]))
        ensure(len(ids)>1,"Singleton negative control")
        rotated.update(zip(ids,ids[1:]+ids[:1]))
    ensure(set(rotated)==set(rotated.values()) and all(meta[k]["duplicate_group"]!=meta[v]["duplicate_group"]
                                                      for k,v in rotated.items()),"Control overlap")
    return rotated


def humans(parent,get,n):
    docs = parent.json("input/manifest.json")["documents"]
    meta = {r["source_id"]:{k:r[k] for k in ("lang","quintile","duplicate_group","sha256")} for r in docs}
    ensure(len(docs)==len(meta)==len({r["duplicate_group"] for r in docs})==n,"Assignment mismatch")
    source = {}
    units = {}
    for d in docs:
        sid = d["source_id"]
        body = parent.bytes("input/"+d["path"]).decode()
        ensure(hexdigest(body.encode())==d["sha256"] and not d["is_test"],"Source integrity")
        source[sid] = words(body)
        ensure(list(source[sid])==reference(body),"Lexical mismatch")
        units[sid] = get(body)
    return meta,source,units


def all_sources(source,n=8):
    # Keep one address unless a phrase really occurs in more than one document.
    lookup = {}
    multiple = defaultdict(set)
    for sid,h in source.items():
        for j in range(len(h)-n+1):
            key = h[j:j+n]
            first = lookup.setdefault(key,sid)
            if first!=sid:
                multiple[key].add(sid)

    def check(sid,g):
        other = {}
        for j in range(len(g)-n+1):
            key = g[j:j+n]
            first = lookup.get(key)
            if first is not None:
                if first!=sid:
                    other.setdefault(first,j)
                for which in multiple.get(key,()):
                    if which!=sid:
                        other.setdefault(which,j)
        return other
    return check


def audit_row(sid,doc,h,units,get,stage,cohort,parent,other):
    ensure(cohort["source_sha256"]==doc["sha256"] and cohort["lang"]==doc["lang"]
           and parent.files[cohort["source_path"]]["sha256"]==doc["sha256"],"Changed H")
    result = dict(lang=doc["lang"],quintile=doc["quintile"],h=doc["sha256"],h_words=len(h),
                  status=cohort["status"],reason=cohort["reason"],source_sats=units is not None)
    note = stage(sid,"summary")
    author = stage(sid,"article")
    ensure((note is None)==(parent.run_id==EXTRACT["extract-only"]),"Missing note")
    brief = ""
    if note:
        first,reply,result["note"] = note
        ensure(reply["meta"]==cohort["summary_meta"] and
               parent.bytes(cohort["source_path"]).decode() in first,"Different summary source")
        brief = reply["normalized"]
        s = words(brief)
        result["s"] = hexdigest(brief.encode())
        result["hs"] = comparison(h,s,units)
    else:
        s = ()
    if author:
        msg,reply,result["writer"] = author
        ensure(reply["meta"]==cohort["article_meta"] and (not note or (brief and brief in msg)),
               "Different material or writer metadata")
        g_text = reply["normalized"]
        g = words(g_text)
        result["g"] = hexdigest(g_text.encode())
        if cohort["status"]=="ok":
            ensure(g and result["g"]==cohort["article_sha256"]==parent.files[cohort["article_path"]]["sha256"]
                   and reply["meta"]["finish_reason"]=="stop","Changed article")
        result["hm"] = comparison(h,words(msg),units)
        result["hg"] = comparison(h,g,units,get(g_text))
        result["sg"] = comparison(s,g,None) if s else None
        result["other_h8"] = other(sid,g)
        if s and g:
            path = {str(k):path_positions(h,s,g,k) for k in (5,8,10,50)}
            ensure(all(v<=min(result["hg"]["coverage"][k],result["sg"]["coverage"][k])
                       for k,v in path.items()),"Invalid path coverage")
            result["hsg"] = path
    ensure((cohort["status"]=="ok" and author and not cohort["reason"])
           or (cohort["status"]=="excluded" and cohort["reason"]),"Missing response without reason")
    return result


def summarize(rows):
    counts = dict(n=len(rows),with_writer=sum("writer" in r for r in rows),
                  accepted=sum(r.get("status")=="ok" for r in rows),
                  official=sum(bool(r.get("official")) for r in rows),
                  losses=dict(Counter(r["reason"] for r in rows if r.get("reason"))))
    for stage in ("hh","hs","hm","hg","sg"):
        details = [r[stage] for r in rows if r.get(stage)]
        if not details:
            continue
        def count(test):
            return sum(bool(test(r)) for r in details)
        info = dict(n=len(details),flag=count(lambda d:d["flags"]),near_only=count(lambda d:d["near_only"]),
                    any8=count(lambda d:d["longest_ge4"]>=8),
                    without50=count(lambda d:d["flags"] and d["longest_ge4"]<50),
                    longest=max(d["longest_ge4"] for d in details))
        for i,k in enumerate(("source_units","target_units")):
            info[k] = dict(available=count(lambda d:d["available"][i]),
                           short=count(lambda d:any(n<4 for _,_,n in d[k])),
                           complete=count(lambda d:any(n>=4 for _,_,n in d[k])))
        info["thresholds"] = {}
        for n in LENGTHS:
            v = [d["coverage"][str(n)]/d["words"] for d in details]
            info["thresholds"][str(n)] = dict(any=sum(x>0 for x in v),mean=statistics.mean(v),
                                              median=statistics.median(v),maximum=max(v))
        counts[stage] = info
    articles = [r for r in rows if r.get("hg")]
    if articles:
        def tally(test):
            return sum(bool(test(r)) for r in articles)
        def s(r):
            return (r.get("hs") and r["hs"]["flags"]) or r["hm"]["flags"]
        def g(r):
            return r["hg"]["flags"]
        counts.update(other_h8=tally(lambda r:r["other_h8"]),
                      path={str(k):tally(lambda r:r.get("hsg",{}).get(str(k))) for k in (5,8,10,50)},
                      before_only=tally(lambda r:s(r) and not g(r)),both=tally(lambda r:s(r) and g(r)),
                      after_only=tally(lambda r:not s(r) and g(r)),neither=tally(lambda r:not s(r) and not g(r)),
                      no_boundary=tally(lambda r:not all(r["hg"]["available"])))
    return counts


def scopes(rows):
    return {lg:summarize([r for r in rows.values() if lg=="ALL" or r["lang"]==lg])
            for lg in ("ALL","ru","en")}


def receipt(target,label,stamp,rows):
    summary = scopes(rows)
    report = plain(dict(id=ID,method=VERSION,inputs=stamp,rows=rows,summary=summary))
    seal(target/(label+".json"),report)
    for lg,d in summary.items():
        fields = [d.get(k,{}) for k in ("hh","hs","hm","hg")]
        print(label,lg,d["n"],d["accepted"],d["official"],*[x.get("flag") for x in fields],
              d.get("path"),d.get("no_boundary"),digest(d)[:10],flush=True)


def audit(root,where,panel,names):
    count,plan = PLANS[panel]
    if panel=="discovery":
        from .edition import NAME
        plan = (*plan,NAME)
    ensure(names and len(set(names))==len(names) and set(names)<=set(plan),"Unregistered comparison")
    def archive(run):
        return open_parent(root/"lab/exports"/(run+".zip"))
    with archive(plan[0]) as ref:
        ensure(ref.run_id==plan[0] and not ref.conditions["synthetic"],"Wrong reference")
        method,read_h = read_units(ref)
        meta,source,units = humans(ref,read_h,count)
        stamp = dict(reference=ref.lineage,method=method)
        rotated = rotation(meta)
        controls = {i:dict(lang=meta[i]["lang"],other=k,
                           hh=comparison(source[i],source[k],units[i],units[k])) for i,k in rotated.items()}
        receipt(where,"control",stamp,controls)
    other = all_sources(source)
    for arm in names:
        with archive(arm) as p:
            ensure(p.run_id==arm and not p.conditions["synthetic"] and
                   p.lineage["input_manifest_sha256"]==stamp["reference"]["input_manifest_sha256"],
                   "Changed assignment")
            boundary,get = read_units(p)
            ensure(boundary==method,"Different SaT method")
            stage = records(p)
            cohort = p.json("cohort.json")
            members = list(csv.DictReader(io.StringIO(p.bytes("tables/memberships.csv").decode("utf-8-sig"))))
            official = {r["source_id"]:r["status"]=="ok" for r in members}
            ensure(len(members)==len(cohort)==count and set(official)==set(meta)=={r["source_id"] for r in cohort},
                   "Lost assignment")
            rows = {}
            for c in cohort:
                sid = c["source_id"]
                own = units[sid] if units[sid] is not None else get(p.bytes(c["source_path"]).decode())
                rows[sid] = audit_row(sid,meta[sid],source[sid],own,get,stage,c,p,other)
                rows[sid]["official"] = official[sid]
            receipt(where,arm,dict(stamp,observed=p.lineage),rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("panel",choices=PLANS)
    parser.add_argument("names",nargs="*")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    target = root/"assessment"/ID/args.panel
    with lock(target/".lock"):
        audit(root,target,args.panel,args.names or PLANS[args.panel][1])
