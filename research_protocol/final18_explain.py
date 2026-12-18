"""Independent decomposition of registered full-roster statistics and perturbation identities."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math
import os
import traceback
import numpy as np
from generation.records import digest
from measurement.statistics import _rank, index_shuffle, tts_histogram
from pipeline.io import filehash, hexdigest, read
from research_reproduction.sampling import stream_jsonl
from .assessment import ensure, statistics
from .final18_external import HOME, OUT, X, SUP
from .replication import seal

HERE=HOME/"final18-explanations-v1"
SIDES=("human","generated")
KEYS=("kl_tts","delta","kl_shuffle","forward","reverse","jsd","wasserstein","small_alpha")
EPS=(1e-10,1e-9,1e-8,1e-6)


def transformations(path):
    """Match the immutable method files of old measurements to the individual changes."""
    plan=read(path/"plan.json")
    observed=set()
    for rec in plan.get("archive",[]):
        if not rec.get("shards"):
            continue
        paths=[base/"runs"/rec["run"]/"datasets"/path.name for base in (X,SUP)]
        [folder]=[f for f in paths if f.is_dir()]
        f=folder/"observations/kl_shuffle.jsonl"
        ensure(filehash(f)==rec["shards"]["kl_shuffle"],"Wrong original alignment shard")
        for r in stream_jsonl(f):
            key=r["source_id"],r["origin"],r["text_sha256"]
            if key in assert_plan:
                continue
            assert_plan.add(key)
            yield key,folder/"transformations"/(r["transformation_signature"]+".json")
    for folder in sorted((path/"measurement").glob("part-*/transformations")):
        for f in sorted(folder.glob("*.json")):
            r=read(f)
            yield (r["source_id"],r["origin"],r["text_sha256"]),f


def trace_case(row,f):
    change=read(f)
    checksum=change.pop("payload_sha256")
    ensure(checksum==digest(change) and change["source_id"]==row["source_id"] and
           change["origin"]==row["origin"] and change["text_sha256"]==row["text_sha256"] and
           change["signature"]==f.stem,"Changed transformation record")
    n=change["sentence_count"]
    moved=change["moved_slots"]
    chosen=change["selected_slots"]
    order=list(range(n))
    for a,b in zip(chosen,reversed(chosen)):
        order[a]=b
    ensure(n>=2 and len(chosen)==round(.7*n) and chosen==sorted(set(chosen)) and order==change["sentence_order"]
           and moved==sum(x!=i for i,x in enumerate(order)) and
           hexdigest(change["shuffled"].encode())==change["shuffled_sha256"],"Inconsistent permutation")
    tr=change["perturbation_trace"]
    ensure(tr["N"]==change["token_count"] and tr["k"]==len(change["substitutions"])
           and (change["perturbed"] is None or
                hexdigest(change["perturbed"].encode())==change["perturbed_sha256"]),"Inconsistent perturbation")
    return dict(n_sent=n,moved=moved,chosen=len(chosen),
                unchanged=change["shuffled_sha256"]==row["text_sha256"],
                lex_same=change["perturbed_sha256"]==row["text_sha256"],
                n=tr["N"],available=tr["A"],target=tr["target_k"],selected=tr["selected"],actual=tr["k"],
                transform=checksum)


def native(slug,lang):
    path=OUT/slug
    label=path/(lang+"-complete.json")
    item=read(label)
    ensure(item["plan"]==filehash(path/"plan.json") and len(item["roster"])==1000,
           "External roster has changed")
    cases={}
    for d in item["roster"]:
        ensure(d["lang"]==lang and d["value"]["usable"],"Hidden missing row")
        key=d["source_id"],d["origin"],d["text_sha256"]
        ensure(key not in cases,"Repeated document")
        cases[key]=dict(source_id=d["source_id"],origin=d["origin"],lang=lang,group=d["group"],
                        norm=d["norm"],text_sha256=d["text_sha256"],split=d["split"],
                        **{k:d["value"][k] for k in ("tts","perturbation","shuffle")})
    fn=HERE/slug/(lang+"-trace.json")
    if not fn.is_file():
        outstanding=set(cases)
        for key,f in transformations(path):
            if key in outstanding:
                cases[key]["change"]=trace_case(cases[key],f)
                outstanding.remove(key)
            if not outstanding:
                break
        ensure(not outstanding,"Lost transformation "+str(len(outstanding)))
        seal(fn,dict(source=filehash(label),coverage=len(cases),rows=list(cases.values())))
    data=read(fn)
    ensure(data["source"]==filehash(label) and len(data["rows"])==1000,"Wrong trace")
    return data["rows"],item["metrics"]


def changes(rows):
    by=Counter(d["change"]["n_sent"] for d in rows)
    def dose(key):
        return sum(d["change"][key] for d in rows)
    n=dose("n")
    zeros=[d for d in rows if d["shuffle"]==0]
    no_op=[d for d in rows if d["change"]["unchanged"]]
    return dict(n=len(rows),sentences_total=dose("n_sent"),two=by[2],
            identity=len(no_op),unchanged_after_move=sum(d["change"]["moved"]>0 for d in no_op),
            zero=len(zeros),zero_but_changed=sum(not d["change"]["unchanged"] for d in zeros),
            positive_but_identical=sum(d["shuffle"]>0 for d in no_op),
            small=sum(d["shuffle"]<1e-12 for d in rows),moved=dose("moved")/dose("n_sent"),
            pooled_tokens=n,ratio_available=dose("available")/n,ratio_target=dose("target")/n,
            ratio_actual=dose("actual")/n,ratio_actual_eligible=dose("actual")/max(1,dose("available")),
            no_lexical_change=dose("lex_same"),zero_delta_input=sum(d["perturbation"]==0 for d in rows),
            median_sentence_count=float(np.median([d["change"]["n_sent"] for d in rows])),
            mean_delta_input=math.fsum(d["perturbation"] for d in rows)/len(rows),
            mean_shuffle_input=math.fsum(d["shuffle"] for d in rows)/len(rows))


def decompose(rows,ref):
    """For the middle two actual alignments use generalized KL terms. Their sum is KL."""
    side={c:[d for d in rows if d["origin"]==c] for c in SIDES}
    langs=sorted(set(r["lang"] for r in rows))
    n=len(rows)//2
    ensure(all(len(side[c])==n for c in SIDES),"Balance")
    aligned=np.zeros((2,128,n))
    same=np.zeros_like(aligned,dtype=bool)
    lang_index=[]
    for i,c in enumerate(SIDES):
        pos=0
        for lang in langs:
            sample=[d for d in side[c] if d["lang"]==lang]
            if not i:
                lang_index.extend([lang]*len(sample))
            for turn in range(128):
                order=sorted(sample,key=lambda d:(_rank(turn,42,lang,d["source_id"],c,0),d["source_id"]))
                aligned[i,turn,pos:pos+len(order)]=[r["shuffle"] for r in order]
                same[i,turn,pos:pos+len(order)]=[r["change"]["unchanged"] for r in order]
            pos+=len(sample)
    scores={}
    for eps in EPS:
        masses=aligned+eps
        p,q=masses/masses.sum(axis=2,keepdims=True)
        contributions=p*(np.log(p)-np.log(q))-p+q
        ensure(np.min(contributions)>-1e-14 and np.all(np.isfinite(contributions)),"General KL terms")
        per_turn=contributions.sum(axis=1)
        scores[str(eps)]=float(np.median(per_turn))
        if eps==EPS[0]:
            ensure(abs(scores[str(eps)]-ref["kl_shuffle"])<1e-10,"KL_shuffle decomposition")
            mids=np.argsort(per_turn,kind="stable")[63:65]
            def component(mask):
                values=np.where(mask,contributions,0.)
                return float(np.mean(values[mids].sum(axis=1)))
            zero=aligned==0
            which=np.array(lang_index)
            breakdown=dict(turns=mids.tolist(),values=per_turn[mids].tolist(),
                only_g=component(zero[1]&~zero[0]),only_h=component(zero[0]&~zero[1]),
                both=component(zero[0]&zero[1]),neither=component(~(zero[0]|zero[1])),
                zero_g_or_h=component(zero[0]|zero[1]),unchanged_g_or_h=component(same[0]|same[1]),
                by_lang={lang:component(which==lang) for lang in langs})
    filtered=[d for d in rows if not d["change"]["unchanged"]]
    alt=index_shuffle(filtered)
    no_id=dict(n=alt["n_h"],value=alt["value"],reason=alt.get("reason"),
               before_rebalance=[sum(r["origin"]==c for r in filtered) for c in SIDES])
    histogram=tts_histogram(*[[r["tts"] for r in side[c]] for c in SIDES])
    point=statistics(rows)
    ensure(all(abs(ref[k]-point[k])<1e-10 for k in KEYS),"Disagreement on released numbers")
    return dict(point=point,lexical_and_sentence={k:changes(v) for k,v in side.items()},bins=histogram,
                shuffle_components=breakdown,epsilon=scores,no_identity_sensitivity=no_id)


def analyze(slug):
    combined=[]
    roots={}
    paths=[(slug,lang) for lang in ("ru","en")] if slug!="llmtrace" else [
        ("llmtrace-"+lang,lang) for lang in ("ru","en")]
    for name,lang in paths:
        label=OUT/name/(lang+"-complete.json")
        if not label.is_file():
            continue
        rows,point=native(name,lang)
        roots[lang]=filehash(label)
        combined.extend(rows)
        publish(slug,lang,rows,point,{lang:roots[lang]})
    if len(roots)==2:
        ref=read(OUT/slug/"all-complete.json")["metrics"]
        publish(slug,"all",combined,ref,roots)
    ensure(roots,"Missing finished result "+slug)


def publish(slug,lang,rows,point,roots):
    dest=HERE/slug/(lang+"-audit.json")
    if not dest.is_file():
        seal(dest,dict(roots=roots,**decompose(rows,point)))
    v=read(dest)
    ensure(v["roots"]==roots,"Analysis inputs changed")
    b=v["shuffle_components"]
    print(slug,lang,"two/no-op/zero/changed zeros",*[tuple(r[k] for k in
          ("two","identity","zero","zero_but_changed")) for r in v["lexical_and_sentence"].values()],
          "terms",*[round(b[k],5) for k in ("only_g","only_h","neither")],
          "no-id",v["no_identity_sensitivity"]["n"],v["no_identity_sensitivity"]["value"],flush=True)


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slug",nargs="+")
    args=cli.parse_args()
    errors=[]
    for name in args.slug:
        try:
            ensure(name.isascii() and name.replace("-","").isalnum(),"Dataset name")
            analyze(name)
        except Exception:
            errors.append(name)
            traceback.print_exc()
    print("errors",errors,flush=True)
    if errors:
        raise SystemExit(2)


if __name__=="__main__":
    main()
