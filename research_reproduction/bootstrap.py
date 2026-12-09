"""Uncertainty of independent benchmark track estimates from verified document observations."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from measurement.bootstrap import ALIGNMENTS, BOOTSTRAP_SEED, ORIGINS, REPEATS, bootstrap_index, make_schedule
from measurement.statistics import tts_histogram
from pipeline.io import canonical, hexdigest, lock, read, save
from .export import verified_benchmark, verified_documents
from .targets import METRICS


def sampling_units(docs):
    """Only explicit publisher groups connect records, including groups spanning both classes."""
    roots = {}
    def find(key):
        while roots.setdefault(key,key) != key:
            roots[key] = roots[roots[key]]
            key = roots[key]
        return key
    known = set()
    for row in docs:
        native = ("document",row["id"])
        evidence = []
        for field in ("topic_id","source_group_id"):
            if row.get(field) not in (None,""):
                evidence.append((field,canonical(row[field]).hex()))
        evidence.extend(("document",hid) for hid in row.get("paired_human_ids",[]))
        for key in evidence:
            roots[find(native)] = find(key)
            known.add(native)
            known.add(key)
    tagged = {find(key) for key in known}
    units = defaultdict(list)
    for i, row in enumerate(docs):
        units[find(("document",row["id"]))].append(i)
    strata = defaultdict(list)
    for key,indices in sorted(units.items()):
        languages = ",".join(sorted({docs[i]["lang"] for i in indices}))
        stratum = ("published_group",languages) if key in tagged else ("independent_document",languages,docs[indices[0]]["origin"])
        strata[stratum].append(indices)
    return strata


def cluster_draws(docs, repeats, seed):
    units = sampling_units(docs)
    draws = np.zeros((repeats,len(docs)),dtype=np.int32)
    rng = np.random.default_rng(seed)
    strata = []
    for key, cells in sorted(units.items()):
        n = len(cells)
        # One multinomial vector is equivalent to sampling n clusters with replacement.
        multiplicities = rng.multinomial(n, np.full(n,1/n), size=repeats)
        for i, indices in enumerate(cells):
            draws[:,indices] = multiplicities[:,i,None]
        strata.append({"basis":key[0],"languages":key[1],"class":key[2] if len(key)>2 else None,
                       "groups":[[docs[i]["source_id"] for i in cell] for cell in cells]})
    return draws,strata


def track_intervals(docs, edges, bins, epsilon, *, repeats=REPEATS, alignments=ALIGNMENTS):
    draws,strata = cluster_draws(docs,repeats,BOOTSTRAP_SEED)
    available = {o:[i for i,r in enumerate(docs) if r["origin"]==o and r.get("shuffle") is not None] for o in ORIGINS}
    schedules = {o:make_schedule([docs[i] for i in indices],draws.max(axis=0)[indices],o,alignments)
                 for o,indices in available.items()}
    fields = {field:{o:[i for i,r in enumerate(docs) if r["origin"]==o and r.get(field) is not None]
                     for o in ORIGINS} for field in ("tts","perturbation")}
    arrays = {f:{o:np.array([docs[i][f] for i in idx]) for o,idx in cells.items()} for f,cells in fields.items()}
    values = {m:[] for m in METRICS}
    for counts in draws:
        h,g = [np.repeat(arrays["tts"][o],counts[fields["tts"][o]]) for o in ORIGINS]
        histogram = tts_histogram(h,g,bins=bins,edges=edges,alphas=(.5,))
        values["kl_tts"].append(histogram["profiles"][0]["value"])
        means = []
        for o in ORIGINS:
            weights = counts[fields["perturbation"][o]]
            means.append(float(weights @ arrays["perturbation"][o])/sum(weights) if weights.any() else 0)
        values["delta_shift"].append(math.log(means[0])-math.log(means[1]) if min(means)>0 else None)
        values["kl_shuffle"].append(bootstrap_index(schedules,{o:counts[available[o]] for o in ORIGINS},epsilon))
    result = {}
    for metric, series in values.items():
        good = [v for v in series if v is not None]
        result[metric] = {"n_defined":len(good),"n_missing":repeats-len(good),
                          "interval":np.quantile(good,[.025,.975]).tolist() if good else [None,None],
                          "replicates":series}
    return {"draws_sha256":hexdigest(draws.astype("<i4",copy=False).tobytes()),
            "document_order":[r["source_id"] for r in docs],"strata":strata,
            "group_limitation":("Group identities unavailable for one or more documents. "
                                "Their resampling assumes independent documents within class and language."
                                if any(s["basis"]=="independent_document" for s in strata) else None),
            "metrics":result,"frozen_edges":edges,"n_draws":repeats,"alignments":alignments}


def calculate(archive, receipt_file, out):
    with verified_benchmark(archive,receipt_file) as (z,receipt,summary,summary_hash), lock(out/".bootstrap.lock"):
        cfg = json.loads(z.read("config.json"))
        manifest = {"schema":1,"benchmark_id":receipt["run_id"],"benchmark_archive_sha256":receipt["sha256"],
                    "summary_sha256":summary_hash,"seed":BOOTSTRAP_SEED,"replicates":REPEATS,
                    "alignments":ALIGNMENTS,"rng":"numpy PCG64 multinomial counts","numpy":np.__version__,
                    "percentiles":[2.5,97.5],"type":"independent_benchmark_group_bootstrap",
                    "schema_draw_counts":"little-endian int32, rows=draws, columns=document_order",
                    "mode":summary["mode"],"results":{}}
        from pipeline.io import filehash
        version = {k:filehash(p) for k,p in {"workflow":Path(__file__),
                    "alignments":Path(make_schedule.__code__.co_filename),"statistics":Path(tts_histogram.__code__.co_filename)}.items()}
        key = hexdigest(canonical([manifest,version]))
        for slug,entry in summary["datasets"].items():
            path = out/(slug+".json")
            if not entry.get("documents_sha256"):
                manifest["results"][slug] = {"reason":entry.get("issues") or "no_measured_documents"}
                continue
            if path.exists():
                item = read(path)
                unsigned = {k:v for k,v in item.items() if k!="sha256"}
                if item["signature"]!=key or hexdigest(canonical(unsigned))!=item["sha256"]:
                    raise ValueError(f"{path} contains a different or damaged calculation")
            else:
                docs = verified_documents(z,slug,entry)
                item = track_intervals(docs,entry["metrics"]["tts_edges"],cfg["analysis"]["bins"],cfg["analysis"]["shuffle_epsilon"])
                item.update(signature=key,dataset=slug)
                item["sha256"] = hexdigest(canonical(item))
                save(path,item)
            manifest["results"][slug] = {"sha256":item["sha256"],"metrics":{
                name:{k:v for k,v in r.items() if k!="replicates"} for name,r in item["metrics"].items()}}
        manifest["implementation_sha256"] = version
        manifest["sha256"] = hexdigest(canonical(manifest))
        path = out/"bootstrap.json"
        if path.exists() and read(path)!=manifest:
            raise ValueError("Bootstrap output already belongs to a different benchmark")
        save(path,manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","receipt","output_directory"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    print(calculate(args.archive,args.receipt,args.output_directory)["sha256"])


if __name__=="__main__":
    main()
