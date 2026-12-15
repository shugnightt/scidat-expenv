"""Which part of the LLMTrace revision contrast depends on the human counterpart?"""
import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

from generation.passages import address, checked_spans
from pipeline.io import filehash, hexdigest, lock, read
from .independent_primary import rank, same
from .replication import seal, ensure
from .trace_chains import STUDY, ROLES, registry
from .trace_outcomes import VER, complete, load_panel, shared_draws
from .uncertainty import bands

ID = "response-components-v1"
EPS = 1e-10


def order_terms(scores,multiplicity):
    """For one language and equal class counts. Weights are unnormalized topic counts."""
    x = np.asarray(scores,float)
    w = np.asarray(multiplicity,float)
    ensure(x.ndim==2 and x.shape[1]==3 and w.ndim==2 and w.shape[1]==len(x)
           and (x>=0).all() and (x<=2).all() and (w>=0).all() and (w.sum(1)==len(x)).all()
           and (w==np.floor(w)).all() and (w@x>0).all(),"Undefined or incompatible masses")
    w = w/len(x)
    mean = w@(x+EPS)
    log_ratio = np.log(x[None]+EPS)-np.log(mean[:,None,:])
    relative_h = (x[None,:,0]+EPS)/mean[:,0,None]
    h = np.sum(w*relative_h*log_ratio[:,:,0],axis=1)
    g = -np.sum(w[:,:,None]*log_ratio[:,:,1:],axis=1)
    paired = h[:,None]-np.sum((w*relative_h)[:,:,None]*log_ratio[:,:,1:],axis=1)
    expected = h[:,None]+g
    ensure(np.isfinite(expected).all() and np.min(expected)>=-1e-11 and np.min(paired)>=-1e-11,
           "Invalid KL")
    gain = g[:,0]-g[:,1]
    per_topic = w*(log_ratio[:,:,2]-log_ratio[:,:,1])
    ensure(np.allclose(gain,per_topic.sum(1),rtol=0,atol=1e-12),"Contribution disagreement")
    return dict(h=h,g=g,paired=paired,expected=expected,gain=gain,contribution=per_topic)


def replay_orders(good,x):
    """Explicitly reconstruct the 128 published hash orders, including their median."""
    def ordered(j,turn):
        def key(i):
            r = good[i][j]
            return (rank(turn,42,r["lang"],r["source_id"],r["origin"],0),r["source_id"])
        return sorted(range(len(good)),key=key)
    a = (x+EPS)/(x+EPS).sum(axis=0)
    z = []
    for turn in range(128):
        p,q,r = [a[ordered(j,turn),j] for j in range(3)]
        z.append([sum(p*np.log(p/t)) for t in (q,r)])
    return np.asarray(z)


def allocation(lex,counts):
    """Split signed change log(H/D) - log(H/U) over exactly these linked topics."""
    a = np.asarray(lex,float)
    ensure(a.shape==(len(a),3) and np.isfinite(a).all() and (a>=0).all(),"Incomplete lexical scores")
    w = counts/len(a)
    mu = w@a
    ensure((mu>0).all(),"Undefined log ratio")
    delta = np.log(mu[:,0,None])-np.log(mu[:,1:])
    change = delta[:,0]-delta[:,1]
    den = mu[:,2]-mu[:,1]
    slope = np.divide(change,den,out=1/mu[:,1],where=abs(den)>1e-12)
    shares = w*(a[:,2]-a[:,1])*slope[:,None]
    ensure(np.allclose(shares.sum(1),change,atol=1e-11,rtol=0),"Signed contributions fail")
    return delta,shares


def contributions(where,shuffle,lex):
    info = {}
    for key in sorted(set(where)):
        inside = np.array([s==key for s in where])
        row = dict(n=int(inside.sum()))
        for label,arr in (("shuffle",shuffle),("signed",lex)):
            z = arr[:,inside].sum(axis=1)
            row[label] = dict(point=float(z[0]),band=bands(z[1:]))
        info[key] = row
    return info


def report(area,plan,texts,panel):
    base = area/panel
    source = base/VER/"summary.json"
    old = read(source)
    early = read(base/VER/"lexical.json")
    ensure(filehash(base/VER/"lexical.json")==old["lexical"] and early["plan"]==filehash(area/"plan.json")
           and filehash(base/"windows/receipt.json")==old["windows"] and
           filehash(base/"shifts/receipt.json")==early["shifts"] and
           filehash(base/VER/"draws.npz")==old["draws_sha256"],"Changed evidence")
    good,missing = complete(load_panel(area,plan,panel,True))
    ensure([r[0]["pair_id"] for r in good]==old["topics"] and missing==old["missing"] and
           len({x["lang"] for row in good for x in row})==1,"Roster or language drift")
    with np.load(base/VER/"draws.npz",allow_pickle=False) as pack:
        counts = pack["counts"]
        actual = np.stack([pack[k+"_kl_shuffle"] for k in ROLES[1:]],axis=1)
    ensure(np.array_equal(counts,shared_draws(len(good))) and
           hexdigest(counts.astype("<i4").tobytes())==old["topic_weights"],"Different resamples")
    counts = np.vstack([np.ones(len(good)),counts])
    x = np.array([[r["shuffle"] for r in group] for group in good])
    e = np.array([[r["perturbation"] for r in group] for group in good])
    terms = order_terms(x,counts)
    replay = replay_orders(good,x)
    delta,shares = allocation(e,counts)
    observed = np.median(replay,axis=0)
    for i,k in enumerate(ROLES[1:]):
        point = old["arms"][k]
        ensure(same(point["paired_shuffle"],terms["paired"][0,i]) and
               same(point["native"]["kl_shuffle"],observed[i]) and
               same(point["native"]["delta"],delta[0,i]),"Source point failed")
    ind = actual[:,0]-actual[:,1]
    exact = terms["gain"][1:]
    out = dict(n=len(good),source=filehash(source),code=filehash(Path(__file__)),
               indexed=observed.tolist(),expected=terms["expected"][0].tolist(),
               finite_mean=replay.mean(0).tolist(),human=float(terms["h"][0]),g=terms["g"][0].tolist(),
               paired=terms["paired"][0].tolist(),delta=delta[0].tolist(),
               indexed_wins=int((ind>0).sum()),expectation_wins=int((exact>0).sum()),
               direction_agrees=int(((exact>0)==(ind>0)).sum()),difference=bands(exact),
               residual=bands(ind-exact),paired_change=bands(np.subtract(*terms["paired"][1:].T)),
               lexical_movement=shares[0].sum().item(),lexical_total=abs(shares[0]).sum().item(),
               zero=[],lengths=[])
    sat = base/"shifts/machine/sentence-boundaries"
    method = read(next(sat.glob("*.json")))["method_sha256"]
    source_rows = {r["key"]:r for t in plan["panels"][panel]["roster"] for r in t["parts"]}
    def sizes(r):
        text = texts[r["source_id"]]
        path = sat/address(method,text)
        n = len(checked_spans(text,path,read(path)))
        meta = source_rows[r["source_id"]]
        ensure(n>=2 and hexdigest(text.encode())==meta["text_sha256"]==r["text_sha256"],"Ineligible sentence set")
        return [meta["words"],r["tokens"],n]
    size = np.array([[sizes(r) for r in group] for group in good])
    for j in range(3):
        which = [k for k,t in enumerate(good) if t[j]["shuffle"]==0]
        zero = Counter(good[k][j]["zero_kind"]["shuffle"] for k in which)
        out["zero"].append(dict(zero))
        out["lengths"].append(dict(medians=np.median(size[:,j],axis=0).tolist(),
                                   means=size[:,j].mean(axis=0).tolist(),few=int(sum(size[:,j,2]<=3)),
                                   exactly_two=int(sum(size[:,j,2]==2)),cv=float(np.std(x[:,j])/x[:,j].mean()),
                                   raw=float(x[:,j].mean()),lex_mean=float(e[:,j].mean())))
    groups = dict(scenario=[t[1]["scenario"] for t in good],
                  sentences=["2-3" if v<=3 else "4-9" if v<10 else "10+" for v in size[:,1,2]],
                  zeros=["both" if d==u==0 else "draft" if d==0 else "revision" if u==0 else "neither"
                         for _,d,u in x],
                  extent=["longer" if d<u else "shorter" if u<d else "unchanged" for d,u in size[:,1:,0]])
    out["parts"] = {k:contributions(v,terms["contribution"],shares) for k,v in groups.items()}
    for part in out["parts"].values():
        ensure(same(sum(a["shuffle"]["point"] for a in part.values()),terms["gain"][0])
               and same(sum(a["signed"]["point"] for a in part.values()),out["lexical_movement"]),
               "Groups do not reproduce the contrast")
    seal(base/ID/"summary.json",out)
    print(panel,out["n"],"indexed",out["indexed"],"expected",out["expected"],
          "wins",out["expectation_wins"],"agree",out["direction_agrees"],"zero",out["zero"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    os.umask(0o077)
    area = root/"assessment"/STUDY
    plan = read(area/"plan.json")
    fresh,texts = registry(root)
    ensure(all(plan[k]==v for k,v in fresh.items()),"Different assignments")
    for name in plan["panels"]:
        with lock(area/name/ID/".lock"):
            report(area,plan,texts,name)
