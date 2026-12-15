"""Measure the scale of all three outcomes without inventing a new generator."""
import argparse
import os
from pathlib import Path

import numpy as np

from measurement.bootstrap import ORIGINS, REPEATS
from measurement.statistics import tts_histogram
from pipeline.io import canonical, filehash, hexdigest, lock, read
from pipeline.segment_source import open_parent
from .assignment import PARENT
from .compare_registry import external, TRACKS
from .independent_primary import same
from .joint_support import (VERSION, FIELDS, SIDES, check_point, reconcile, reference_sample)
from .paired_grid import members, verify_group
from .replication import FRESH, seal, ensure
from .uncertainty import (bands, check_measurements, difference, distribution, load,
                          mean_by_group, order_index, persist)

ID = "human-controls-15-v1"
SIZES = {FRESH:128,PARENT:60}
OUTPUTS = (*FIELDS,"forward","reverse")


def seed_for(*stream):
    return int(hexdigest(canonical([ID,*stream]))[:16],16)


def original(root,name):
    chosen, manifest = members(root,[name])
    rows,summary = load(root/"assessment"/name/"whole")
    verify_group([rows],chosen,"whole",manifest["signature"])
    arm = manifest["arms"][name]
    ensure(len(chosen)==2*SIZES[name] and arm["observations"]==summary["observations_sha256"],
           "Unexpected support")
    with open_parent(root/"lab/exports"/(name+".zip")) as package:
        ensure(package.run_id==name and not package.conditions["synthetic"] and
               package.files["input/manifest.json"]["sha256"]==arm["input"],"Archive mismatch")
        index = {(r["source_id"],r["origin"]):r for r in package.json("measurements.json")}
        for r in rows:
            other = index[r["source_id"],r["origin"]]
            ensure(all(r[k]==other[k] for k in ("text_sha256","measurement_signature","tts",
                                                "perturbation","shuffle","lang")), "Measurement drift")
        arm["lineage"] = package.lineage
    pairs = {}
    for lang in ("ru","en"):
        pairs[lang] = [[r for r in sorted(rows,key=lambda x:x["source_id"])
                        if r["origin"]==o and r["lang"]==lang] for o in ORIGINS]
        a,b = pairs[lang]
        ensure(len(a)==len(b)==SIZES[name] and [t["source_id"] for t in a]==[t["source_id"] for t in b],
               "Unpaired rows")
    return pairs,chosen,manifest


def split_weights(rows, rng, n, per, fixed=0):
    """The first fixed items, if present, must already constitute a balanced control side."""
    q = np.array([r["quintile"] for r in rows])
    blocks = sorted(set(q))
    ensure(len(blocks)==5 and fixed in (0,5*per),"Unexpected design")
    h,g = [np.zeros((n,len(rows)),dtype=np.uint8) for _ in ORIGINS]
    h[:,:fixed] = 1
    for block in blocks:
        idx = np.flatnonzero(q[fixed:]==block)+fixed
        take = per if fixed else 2*per
        ensure(len(idx)>=take and (not fixed or (q[:fixed]==block).sum()==per),"Not enough separate H")
        chosen = np.stack([rng.choice(idx,take,replace=False) for _ in range(n)])
        if not fixed:
            np.put_along_axis(h,chosen[:,:per],1,axis=1)
        np.put_along_axis(g,chosen[:,-per:],1,axis=1)
        ensure(all(np.all(w[:,q==block].sum(axis=1)==per) for w in (h,g)), "Stratum drift")
    ensure(not np.any(h*g),"Reused H on two sides")
    return np.column_stack((h,g))


def scheme(inputs,lang,mode,name,n):
    rng = np.random.default_rng(seed_for(lang,mode,name))
    h,g = inputs[name][lang]
    def relabel(group,origin):
        return [dict(r,origin=origin) for r in group]

    if mode=="swap":
        # At most one occurrence of an ID per side in each realization.
        x = rng.integers(0,2,size=(n,len(h)),dtype=np.uint8)
        return (h+relabel(g,"human")+g+relabel(h,"generated"),np.column_stack((1-x,x,1-x,x)))
    ensure(name==PARENT and mode in ("fixed","pooled"),"Unknown control")
    people = h+inputs[FRESH][lang][0]
    return (people+relabel(people,"generated"),
            split_weights(people,rng,n,12,len(h) if mode=="fixed" else 0))


def score(rows,weights):
    """Every selected ID occurs at most once per pseudo-label within a draw."""
    columns = [np.array([i for i,r in enumerate(rows) if r["origin"]==o]) for o in ORIGINS]
    tts = np.array([r["tts"] for r in rows])
    limits = np.linspace(min(tts),max(tts),13)
    stats = distribution(rows,weights,limits)
    h,g = [mean_by_group(rows,weights,o,"perturbation") for o in ORIGINS]
    delta = np.log(h)-np.log(g)
    f,r = [],[]
    for w in weights:
        groups = [tts[i[w[i].astype(bool)]] for i in columns]
        t = tts_histogram(*groups,alphas=(.5,))["profiles"][0]
        f.append(t["forward"])
        r.append(t["reverse"])
    f,r = np.asarray(f),np.asarray(r)
    stats.update(forward=f,reverse=r,adaptive_tts=abs(f-r),delta=delta,abs_delta=abs(delta),
                 kl_shuffle=order_index(rows,weights))
    check_measurements(rows,weights,stats,limits)
    result = {k:stats["adaptive_tts" if k=="kl_tts" else k] for k in OUTPUTS}
    ensure(all(np.all(np.isfinite(v)) for v in result.values()),"Undefined control observations")
    for j in (0,len(weights)//2,len(weights)-1):
        chosen = [r for r,keep in zip(rows,weights[j],strict=True) if keep]
        point = check_point(chosen)
        ensure(all(same(point[k],arr[j]) for k,arr in result.items()),"Scalar disagreement")
    return result


def control(folder,rows,weights,observed):
    stamp = dict(code=filehash(Path(__file__)),rows=hexdigest(canonical(rows)),
                 weights=hexdigest(weights.tobytes()),observed=observed)
    if (folder/"summary.json").exists():
        report = read(folder/"summary.json")
        ensure(report["stamp"]==stamp and filehash(folder/"draws.npz")==report["draws_sha256"],
               "Stale diagnostic")
        with np.load(folder/"draws.npz",allow_pickle=False) as arrays:
            return {k:arrays[k] for k in OUTPUTS}, report
    samples = score(rows,weights)
    info = dict(stamp=stamp,intervals={k:bands(v) for k,v in samples.items()},
                lower_than_observed=difference(observed,samples))
    persist(folder,info,samples)
    return samples,info


def run(root):
    base = root/"assessment"
    folder = base/ID
    records,people,plans = {},[],{}
    for name in SIZES:
        records[name],current,plans[name] = original(root,name)
        people.extend(current)
    for field in ("duplicate_group","source_id","sha256"):
        ensure(len({r[field] for r in people})==len(people),"Repeated document: "+field)
    signature = plans[FRESH]["signature"]
    ensure(plans[PARENT]["signature"]==signature,"Different protocols")
    spec = dict(design=filehash(Path(__file__).with_name("human-controls.md")),code=filehash(Path(__file__)),
                numpy=np.__version__,repeats=REPEATS,rosters=plans,
                helpers={k:filehash(Path(__file__).with_name(k+".py")) for k in
                         ("uncertainty","joint_support","paired_grid","independent_primary")})
    seal(folder/"plan.json",spec)
    observed,controls = {},{}
    for lang in ("ru","en"):
        for name,n in SIZES.items():
            h,g = records[name][lang]
            point = check_point(h+g)
            twin = check_point(h+[dict(r,origin="generated") for r in h])
            ensure(all(same(twin[k],0.) for k in OUTPUTS if k!="kl_shuffle"),"Identity arithmetic")
            observed.setdefault(lang,{})[name] = dict(actual=point,duplicate=twin)
            cell = controls[lang,n] = {"duplicate":twin,"actual":point}
            print(lang,name,"original",point,"duplicate index",twin["kl_shuffle"],flush=True)
            for mode in (("swap","fixed","pooled") if name==PARENT else ("swap",)):
                rows,w = scheme(records,lang,mode,name,REPEATS)
                cell[mode],result = control(folder/lang/name/mode,rows,w,point)
                print(lang,name,mode,[round(result["intervals"][k]["q"][1],5) for k in OUTPUTS],
                      result["lower_than_observed"]["joint"],flush=True)
    seal(folder/"observed.json",observed)
    for section in SIDES:
        registry = external(root,section)
        ensure(set(registry)==set(TRACKS),"Incomplete registry")
        out = {}
        for slug in TRACKS:
            meta = registry[slug]
            ensure(meta["signature"]==signature,"Incomparable measurements")
            info,rows = reconcile(root,section,slug,meta)
            record = out[slug] = dict(admitted=info["admitted"],coverage=info["coverage"],sample=info["sample"])
            if not info["admitted"]:
                continue
            lang = meta["language"].lower()
            for n in SIZES.values():
                stamp = dict(info)
                _,draws = reference_sample(base/VERSION/"cache"/section/str(n)/slug,rows,stamp,n)
                comparisons = {}
                for mode,group in controls[lang,n].items():
                    comparisons[mode] = difference(draws,{k:group[k] for k in FIELDS})
                record[str(n)] = dict(control=comparisons,reference=stamp["draws"])
                print(section,slug,n,{k:v["joint"] for k,v in comparisons.items()},flush=True)
        seal(folder/(section+".json"),out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root = p.parse_args().root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"assessment"/ID/".lock"):
        run(root)
