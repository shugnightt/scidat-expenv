"""Document-level diagnostics for every old release, with held-by-source layout controls."""
from collections import Counter
import os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from generation.records import digest
from pipeline.io import filehash, read, save
from . import final18_archive as audit
from . import final18_quality as policy
from .night18_score import SIDES, FIELDS
from .assessment import statistics
from .independent_primary import scalar
from .replication import seal

LAYOUT = ("digits","punct","doubles","brackets","dashes","quotes","colons","dots","semis","lists")
SIGNALS = ("chat","refs","meta","abstract","mark","slot")


def style(d):
    return [d[f]*1000/max(1,d["chars"]) for f in LAYOUT] + [int(d[f]) for f in SIGNALS]


def layout_score(rows):
    """Fixed ridge L2=1 on z-scored layout only. Five folds keep pairs intact."""
    if len(rows)<25:
        return None
    ids = sorted(range(len(rows)),key=lambda i:digest(["final18-style-v1",rows[i]["h"]]))
    x=np.array([style(rows[i][s]) for i in ids for s in ("H","G")],float)
    y=np.tile([-1,1],len(rows))
    group=np.repeat(np.arange(len(rows))%5,2)
    prediction=np.zeros(len(y))
    for k in range(5):
        val = group==k
        tr = x[~val]
        z = (x-tr.mean(0))/np.maximum(tr.std(0),1e-8)
        z[:,tr.std(0)<1e-8]=0
        coef = np.linalg.solve(z[~val].T@z[~val]+np.eye(x.shape[1]),z[~val].T@y[~val])
        prediction[val]=z[val]@coef
    n=len(rows)
    return float((rankdata(prediction)[y>0].sum()-n*(n+1)/2)/(n*n))


def summarize(rows):
    valid=[r for r in rows if r["G"]]
    if not valid:
        return {"assigned":len(rows),"articles":0}
    calls=[j for r in rows for j in r["journal"]]
    ratio=[r["compare"]["ratio"] for r in valid]
    return dict(assigned=len(rows),articles=len(valid), attempts=len(calls),
                status=dict(Counter(j["state"] for j in calls)),
                rejections=dict(Counter(j["reason"] for j in calls if j["reason"])),
                calls=dict(Counter(j["stage"] for j in calls)),
                observed_usage=sum(j["completion"] is not None and j["prompt"] is not None for j in calls),
                sums={k:sum(j[k] or 0 for j in calls) for k in ("secs","prompt","completion")},
                chars=[float(x) for x in np.quantile(ratio,[.1,.5,.9])],
                within=sum(.8<=x<=1.2 for x in ratio),
                copy={str(k):sum(r["compare"]["contiguous"]>=k for r in valid) for k in (10,25,50)},
                incidence={s:{k:sum(bool(r[s][k]) for r in valid) for k in (*SIGNALS,"repeat25")} for s in ("H","G")},
                auc=layout_score(valid))


def main(root,out):
    old=root/"assessment/history18-v1/verified"
    zz={int(f.stem):read(f) for f in sorted(old.glob("??.json"))}
    raw={i:read(out/"all"/f"{i:02d}.json") for i in zz}
    info={}
    for i,run in zz.items():
        assert raw[i]["archive"]==run["sha"]
        info[i]={d["source_id"]:d for d in run["rows"]}
        for r in raw[i]["rows"]:
            d=info[i][r["source_id"]]
            assert d["h"]==r["h"] and d["g"]==r["g"]
    results={}
    groups={f"{i:02d}":[i] for i in zz}
    groups.update(dict(NIGHT=list(range(39,46)), BASIC=[13,14,18,27], V2CONTROL=[7,8],
                       V34ORIG=[10,1]))
    for key,seq in groups.items():
        for l in ("ru","en"):
            found, gp, pub, ng = {},set(),set(),set()
            for i in seq:
                for r in raw[i]["rows"]:
                    d=info[i][r["source_id"]]
                    if (d["lang"]!=l or r["h"] in found or d["grp"] in gp
                            or (d["pub"] and d["pub"] in pub) or d["raw"] in ng):
                        continue
                    found[r["h"]]=r
                    gp.add(d["grp"])
                    pub.add(d["pub"])
                    ng.add(d["raw"])
            if found:
                results[key+"-"+l]=summarize(list(found.values()))
    save(out/"history-diagnostics.json",dict(summaries=results,code=filehash(Path(__file__))))
    for group in ("NIGHT","BASIC","V2CONTROL","V34ORIG","31","32","28","30"):
        for l in ("ru","en"):
            r=results[group+"-"+l]
            print(group,l,r["articles"],"style",round(r["auc"],3),"within",r["within"],"both stages",
                  r["calls"].get("summary"),"of",r["assigned"],"prompt/response",*[round(v/r["articles"])
                  for v in list(r["sums"].values())[1:]],flush=True)
    # This is an analysis of pre-existing answers, not a simulation of a new retry.
    keep = []
    for i in range(39,46):
        run=zz[i]
        base=root/"lab/runs"/run["name"]/"result"
        _, docs=audit.sources_from(base/"input")
        for d in docs:
            row=info[i][d["source_id"]]
            js=audit.journals(base,d)
            article=next(j["response"] for j in js if j["stage"]=="article" and j["state"]=="succeeded")
            if d["lang"]=="en":
                reason=policy.reason_en("article",article,d,None)
                if reason is None:
                    assert audit.hexdigest(policy.render_en(article).encode())==row["g"]
            else:
                op=next(j["response"] for j in js if j["stage"]=="opening" and j["state"]=="succeeded")
                reason=policy.reason_ru("opening",op,d,None,None) or policy.reason_ru("article",article,d,None,op["normalized"])
            if reason is None and row["d"]:
                keep.append(row)
    for lang in ("ru","en"):
        cohort = [d for d in keep if d["lang"]==lang]
        rows = [dict(source_id=d["source_id"],pair_id=d["source_id"],lang=lang,origin=s,
                     tokens=a[0],tts=a[1],perturbation=a[2],shuffle=a[3]) for d in cohort for s,a in zip(SIDES,d["d"])]
        values=statistics(rows)
        second=scalar(rows)
        assert max(abs(values[k]-second[k]) for k in FIELDS)<1e-9
        dd={r["source_id"]:r for i in groups["NIGHT"] for r in raw[i]["rows"]}
        desc=summarize([dd[d["source_id"]] for d in cohort])
        seal(out/("history-projection-"+lang+".json"),dict(admission=filehash(Path(policy.__file__)),
                    rows=rows,values=values,second=second,descriptive=desc))
        print("frozen-filter",lang,len(rows)//2,[round(values[k],6) for k in FIELDS],
              round(desc["auc"],3),desc["copy"],desc["incidence"],flush=True)


if __name__=="__main__":
    main(Path(os.environ["R"]),Path(os.environ["F"]))
