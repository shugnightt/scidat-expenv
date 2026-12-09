"""Freeze one threshold per metric from a verified independent benchmark ZIP."""
import argparse
import math
import re
import statistics
from pathlib import Path

from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from .sampling import catalog

METRICS = ("kl_tts", "delta_shift", "kl_shuffle")


def track_value(entry, metric):
    coverage = entry.get("coverage", {}).get(metric, {}).get("by_class", {})
    h, g = (coverage.get(c, {}) for c in ("human","machine"))
    denominators = {"n_h":h.get("defined",0), "n_g":g.get("defined",0),
                    "selected_h":h.get("selected",0), "selected_g":g.get("selected",0)}
    field = "delta_shift_abs" if metric == "delta_shift" else metric
    value = entry.get("metrics", {}).get(field)
    if metric == "kl_shuffle" and value is not None:
        idx = entry["metrics"]["index_shuffle"]
        denominators.update(indexed_h=idx["n_h"], indexed_g=idx["n_g"])
    reason = None
    if metric not in entry.get("observation_sha256", {}):
        reason = entry.get("errors",{}).get(metric) or "; ".join(entry.get("issues",[])) or "not_measured"
    elif value is None:
        reason = entry["metrics"].get(metric+"_reason") or "scientifically_undefined"
    elif not _finite(value) or value < 0:
        raise ValueError(f"Invalid track value for {metric}")
    elif (entry["statistics"].get("selection_scope") not in {"full_bilingual","full_monolingual"}
          or any(c.get("selected") != 500 for c in (h,g))):
        reason = "supplementary_sample_size"
    elif metric == "kl_tts" and min(c["defined"]/c["selected"] for c in (h,g)) < .8:
        reason = "tts_coverage_below_80_percent"
    return {"value":value, "reason":reason, **denominators}


def _finite(value):
    return type(value) in (float,int) and math.isfinite(value)


def _median(rows):
    return statistics.median(rows.values()) if rows else None


def calibration(summary):
    tracks = catalog()
    full_registry = set(summary["datasets"]) == set(tracks)
    scientific = summary["mode"] == "research" and summary["backend"] == "live"
    result = {}
    for metric in METRICS:
        observations = {slug:track_value(summary["datasets"].get(slug,{}),metric) for slug in tracks}
        included = {k:v["value"] for k,v in observations.items() if not v["reason"]}
        reason = ("technical_fixture" if not scientific else "partial_registry" if not full_registry else
                  "nonofficial_calibration_profile" if summary["profiles"][metric] != summary["calibration_profiles"][metric] else
                  "no_eligible_tracks" if not included else None)
        value = _median(included) if reason is None else None
        unrestricted = {k:r["value"] for k,r in observations.items()
                        if r["reason"] in {None,"tts_coverage_below_80_percent"}}
        result[metric] = {"value":value, "reason":reason, "operator":"<=",
                          "transform":"abs" if metric=="delta_shift" else "identity",
                          "profile":summary["profiles"][metric], "included":list(included),
                          "omitted":{k:r["reason"] for k,r in observations.items() if r["reason"]},
                          "observations":observations, "n_tracks":len(included),
                          "preliminary":len(included)!=len(tracks) or reason is not None,
                          "leave_one_track_out":{k:_median({s:v for s,v in included.items() if s!=k}) for k in included},
                          "short_text_rule":"at_least_80_percent_each_class" if metric=="kl_tts" else None}
        if metric=="kl_tts":
            result[metric]["without_coverage_cut"] = {"tracks":list(unrestricted),"median":_median(unrestricted)}
    common = set(result["delta_shift"]["included"]) & set(result["kl_shuffle"]["included"])
    for metric in ("delta_shift","kl_shuffle"):
        vals = {k:result[metric]["observations"][k]["value"] for k in sorted(common)}
        result[metric]["common_shift_tracks"] = {"tracks":list(vals),"median":_median(vals)}
    return result


def freeze(archive, receipt_file, destination):
    from .export import verified_benchmark
    with verified_benchmark(archive,receipt_file) as (_,receipt,summary,summary_hash):
        obj = {"type":"scidat-benchmark-targets","schema":1,"benchmark_id":receipt["run_id"],
               "mode":summary["mode"],"backend":summary["backend"],"benchmark_archive_sha256":receipt["sha256"],
               "benchmark_receipt_sha256":filehash(receipt_file),"input_manifest_sha256":summary["input_manifest_sha256"],
               "summary_sha256":summary_hash, "registry_size":len(catalog()),
               "tracks_requested":list(summary["datasets"]), "metrics":calibration(summary)}
    obj["sha256"] = hexdigest(canonical(obj))
    with lock(destination.with_suffix(destination.suffix+".lock")):
        if destination.exists() and read(destination)!=obj:
            raise ValueError("Threshold artifact already exists for a different benchmark")
        save(destination,obj)
    return verify_targets(destination)


def verify_targets(path_or_dict):
    obj = path_or_dict if isinstance(path_or_dict,dict) else read(Path(path_or_dict))
    if (obj.get("type")!="scidat-benchmark-targets" or obj.get("schema")!=1 or
            hexdigest(canonical({k:v for k,v in obj.items() if k!="sha256"}))!=obj.get("sha256")
            or set(obj["metrics"])!=set(METRICS)):
        raise ValueError("Invalid threshold artifact identity or integrity")
    identifier(obj.get("benchmark_id"))
    if any(not re.fullmatch(r"[a-f0-9]{64}",str(obj.get(key,""))) for key in
           ("benchmark_archive_sha256","benchmark_receipt_sha256","input_manifest_sha256","summary_sha256")):
        raise ValueError("Threshold artifact missing benchmark provenance")
    registry = set(catalog())
    requested = obj.get("tracks_requested",[])
    if obj.get("registry_size")!=len(registry) or len(requested)!=len(set(requested)) or set(requested)-registry:
        raise ValueError("Invalid threshold coverage")
    for metric,item in obj["metrics"].items():
        profile = item["profile"]
        if (profile["sha256"] != hexdigest(canonical(profile["settings"])) or not profile.get("id") or item["operator"]!="<="
                or item["transform"]!=("abs" if metric=="delta_shift" else "identity")):
            raise ValueError("Invalid threshold metric profile")
        observed = item["observations"]
        included = {k for k,r in observed.items() if not r["reason"]}
        if (set(observed)!=registry or included!=set(item["included"]) or len(item["included"])!=len(included)
                or item["n_tracks"]!=len(included) or item["omitted"]!={k:r["reason"] for k,r in observed.items() if k not in included}):
            raise ValueError("Invalid threshold inclusion ledger")
        if item["value"] is None:
            if not item["reason"]:
                raise ValueError("Missing threshold must carry a reason")
        elif (obj["mode"]!="research" or obj["backend"]!="live" or item["reason"] or
              set(requested) != registry or not _finite(item["value"]) or item["value"]<0
              or item["value"]!=_median({k:item["observations"][k]["value"] for k in item["included"]})):
            raise ValueError("Invalid benchmark median")
    return obj


def compare_target(targets, metric, value, profile_sha256):
    if metric not in METRICS:
        raise ValueError(f"Unknown calibration metric {metric}")
    if targets is None:
        return {"status":"threshold_unavailable","threshold":None,"passed":None}
    item = verify_targets(targets)["metrics"][metric]
    threshold = item["value"]
    status, passed = "threshold_unavailable", None
    if threshold is not None and item["profile"]["sha256"]!=profile_sha256:
        status = "incomparable"
    elif threshold is not None:
        if value is None:
            status = "observation_unavailable"
        elif not _finite(value):
            raise ValueError("Invalid observation")
        else:
            passed = (abs(value) if metric=="delta_shift" else value) <= threshold
            status = "passed" if passed else "exceeded"
    return {"status":status,"threshold":threshold,"passed":passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","receipt","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    result = freeze(args.archive,args.receipt,args.output)
    print(result["benchmark_id"],result["sha256"])


if __name__=="__main__":
    main()
