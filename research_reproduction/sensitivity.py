"""Recompute the benchmark medians at a specified V2 sample size, without new model inference."""
import argparse
import json
import statistics
from pathlib import Path

from pipeline.io import canonical, hexdigest, lock, read, save
from measurement.statistics import index_shuffle, tts_histogram
from .benchmark import _delta, CLASSES
from .targets import METRICS
from .export import verified_benchmark, verified_documents


def subdraw(docs, n, seed, turn):
    """Without replacement. Preserve bilingual even cells and select by immutable identity."""
    langs = sorted({r["lang"] for r in docs})
    quotas = {lang:n//len(langs) + int(i < n%len(langs)) for i,lang in enumerate(langs)}
    chosen = []
    for label in CLASSES:
        for lang,size in quotas.items():
            cell = [r for r in docs if r["label"]==label and r["lang"]==lang]
            if len(cell)<size:
                return []
            cell.sort(key=lambda r:hexdigest(canonical([seed,turn,lang,label,r["source_id"]])))
            chosen.extend(cell[:size])
    return chosen


def sensitivity(archive, receipt_file, n, repeats=100, seed=42):
    if type(n) is not int or n<1 or type(repeats) is not int or repeats<1:
        raise ValueError("Sample size and number of repeats must be positive integers")
    with verified_benchmark(archive,receipt_file) as (z,receipt,summary,_):
        cfg = json.loads(z.read("config.json"))
        cohorts, omissions = {}, {}
        for slug, entry in summary["datasets"].items():
            if entry.get("statistics",{}).get("selection_scope") not in {"full_bilingual","full_monolingual"} or not entry.get("documents_sha256"):
                omissions[slug] = "track_outside_full_size_comparison"
                continue
            docs = verified_documents(z,slug,entry)
            if not subdraw(docs,n,seed,0):
                omissions[slug] = "insufficient_frozen_documents"
                continue
            cohorts[slug] = docs
    result = {"study":"repeated_downsampling_without_replacement","archive_sha256":receipt["sha256"],
              "run_id":receipt["run_id"],"mode":summary["mode"],"n_per_class":n,"repeats":repeats,
              "seed":seed,"omissions":omissions,"turns":[]}
    for turn in range(repeats):
        track_results, medians = {}, {}
        for slug, docs in cohorts.items():
            selected = subdraw(docs,n,seed,turn)
            groups = {c:[r for r in selected if r["label"]==c] for c in CLASSES}
            values = [[r["tts"] for r in group if r.get("tts") is not None] for group in groups.values()]
            edges = summary["datasets"][slug]["metrics"]["tts_edges"]
            tts = tts_histogram(*values,bins=cfg["analysis"]["bins"],edges=edges)["profiles"][0]["value"]
            idx = index_shuffle([{**r,"shuffle":r.get("shuffle")} for r in selected],
                                seed=cfg["seed"],epsilon=cfg["analysis"]["shuffle_epsilon"])
            track_results[slug] = {"kl_tts":tts if all(len(v)>=.8*n for v in values) else None,
                                   "tts_defined_hg":list(map(len,values)), "kl_shuffle":idx["value"],
                                   "delta_shift":_delta(groups)["delta_shift_abs"],
                                   "membership_sha256":hexdigest(canonical([r["source_id"] for r in selected]))}
        for metric in METRICS:
            values = [v[metric] for v in track_results.values() if v[metric] is not None]
            medians[metric] = statistics.median(values) if values else None
        result["turns"].append({"turn":turn,"tracks":track_results,"medians":medians})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","receipt","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--n-per-class",required=True,type=int)
    parser.add_argument("--repeats",default=100,type=int)
    args = parser.parse_args()
    result = sensitivity(args.archive,args.receipt,args.n_per_class,args.repeats)
    with lock(args.output.with_suffix(".lock")):
        if args.output.exists() and read(args.output)!=result:
            raise ValueError("Another sensitivity study already occupies this path")
        save(args.output,result)


if __name__=="__main__":
    main()
