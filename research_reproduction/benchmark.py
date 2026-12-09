"""Official RU/EN benchmark. The paired and independent routes share document measurement."""
from pathlib import Path
from time import monotonic

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, read, save, write_bytes
from measurement.statistics import delta_shift, index_shuffle, tts_histogram
from .sampling import catalog, checked_manifest, stream_jsonl

FIELDS = {"kl_tts":"tts", "phd_human":"phd", "phd_machine":"phd", "mle":"mle",
          "delta_shift":"perturbation", "kl_shuffle":"shuffle"}
CLASSES = ("human", "machine")


def configuration(cfg, datasets, mode, backend):
    root = Path(__file__).resolve().parents[1]
    required = {"selection","protocol_id","seed","per_class","split","measurement","transforms","analysis"}
    if (set(cfg) != required or cfg["selection"] != "official-ru-en-v2" or cfg["split"] != "test"
            or cfg["seed"] != 42 or cfg["per_class"] != 500 or not cfg["protocol_id"]
            or mode == "research" and backend != "live"):
        raise ValueError("Invalid RU/EN benchmark configuration")
    cfg = dict(cfg)
    for key, path in (("analysis","pipeline/analysis-defaults.json"), ("transforms","transforms/defaults.json"),
                      ("measurement","measurement/defaults.json")):
        defaults = read(root / path)
        if not isinstance(cfg[key], dict) or set(cfg[key]) - set(defaults):
            raise ValueError(f"Unknown settings for {key}")
        cfg[key] = {**defaults, **cfg[key]}
    if cfg["analysis"]["pseudocount"] != .5:
        raise ValueError("The benchmark computes 0.5 and 1e-6 together; the primary pseudocount must be 0.5")
    return {**cfg, "per_class": 2 if mode == "smoke" else cfg["per_class"], "schema":2, "mode":mode,
            "backend":backend, "datasets":datasets}


def _observations(dest, manifest):
    samples = []
    for row, identity in zip(stream_jsonl(dest/"sample.jsonl"), manifest["documents"], strict=True):
        if any(row[key] != val for key,val in identity.items()) or hexdigest(row["text"].encode()) != row["text_sha256"]:
            raise ValueError("Document does not match the frozen benchmark sample")
        # A document locator is namespaced by track; classes are never paired.
        samples.append({"source_id":manifest["dataset"] + "/" + row["id"], "text":row["text"],
                        "lang":row["language"], "origin":"human" if row["label"] == "human" else "generated"})
    return samples


def _observation(row, metric):
    field = FIELDS[metric]
    obs = {"source_id":row["source_id"], "origin":row["origin"], "text_sha256":row["text_sha256"],
           "measurement_signature":row["measurement_signature"],
           field:row[field], "reasons":[s for s in (*row["reasons"], *row.get("diagnostic_reasons",[])) if s.startswith(field + ":")]}
    if metric in {"delta_shift","kl_shuffle"}:
        obs["transformation_signature"] = row["transformation_signature"]
        if metric=="delta_shift":
            obs["dose"] = {k:v for k,v in row.get("perturbation_trace",{}).items() if k != "substitutions"}
            for name in ("fixed_density_trace","public_lexical_trace"):
                obs[name] = {k:v for k,v in (row.get(name) or {}).items() if k != "substitutions"}
        obs["shift_profiles"] = {name:{field:profile.get(field),
                                   **{k:profile.get(k) for k in ("signature","encoder","lexical_operator","sentence_operator")},
                                   "reasons":[s for s in profile.get("reasons",[])
                                            if s.startswith(field + ":")], "e5_coverage":profile.get("e5_coverage", {})}
                                 for name,profile in row["shift_profiles"].items()}
    elif metric == "kl_tts":
        obs.update(window_coverage=row["window_coverage"], token_coverage=row["token_coverage"])
    else:
        obs["fit"] = row["fits"][field]
    return obs


def _measure_selected(dest, cfg, samples, metrics, notify):
    from measurement.engine import measure
    records = measure(samples, dest, cfg, progress=notify, synthetic=cfg["backend"] == "synthetic", metrics=metrics)
    if len(records) != len(samples):
        raise ValueError("Shared measurement returned an incomplete sample")
    shards = {}
    for metric in metrics:
        rows = []
        for sample, record in zip(samples, records, strict=True):
            if (sample["source_id"],sample["origin"],hexdigest(sample["text"].encode())) != (
                    record["source_id"],record["origin"],record["text_sha256"]):
                raise ValueError("Shared measurement changed document identity")
            label = "human" if sample["origin"] == "human" else "machine"
            if not metric.startswith("phd_") or metric == "phd_" + label:
                rows.append(_observation(record, metric))
        target = dest/"observations"/(metric + ".jsonl")
        write_bytes(target, b"".join(canonical(r)+b"\n" for r in rows))
        shards[metric] = filehash(target)
    return shards


def measure_tracks(run, cfg, selected, metrics):
    from .encoders import encoder_manifest
    from .experiment import progress
    unknown = set(metrics)-FIELDS.keys()
    if unknown:
        raise ValueError(f"Unsupported benchmark metrics: {unknown}")
    env = encoder_manifest({k:cfg["measurement"][k] for k in ("device","offline_models","context_length",
                           "context_margin","encoder_batch_size")}, synthetic=cfg["backend"] == "synthetic")
    if (run/"environment.json").exists() and read(run/"environment.json") != env:
        raise ValueError("Benchmark runtime changed; choose a new run ID")
    save(run/"environment.json", env)
    path = run/"measurement-status.json"
    state = read(path) if path.exists() else {}
    for slug in selected:
        dest = run/"datasets"/slug
        if not (dest/"manifest.json").is_file():
            continue
        manifest = checked_manifest(dest)
        if manifest["status"] != "prepared":
            continue
        entry = state.setdefault(slug, {"requested":[], "shards":{}, "errors":{}, "manifest_sha256":manifest["manifest_sha256"]})
        if entry["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ValueError(f"Frozen benchmark manifest changed for {slug}")
        entry["requested"] = sorted(set(entry["requested"]) | set(metrics))
        pending = []
        for metric in metrics:
            shard = dest/"observations"/(metric+".jsonl")
            if not shard.is_file() or filehash(shard) != entry["shards"].get(metric):
                pending.append(metric)
                entry["shards"].pop(metric, None)
        save(path,state)
        if not pending:
            continue
        samples = _observations(dest, manifest)
        last_report = 0.
        def notify(stage, done, total, **details):
            nonlocal last_report
            now = monotonic()
            if now-last_report >= 30 or done == total:
                progress(run, stage, "checkpoint", dataset=slug, done=done, total=total, **details)
                last_report = now
        def compute(wanted):
            entry["shards"].update(_measure_selected(dest, cfg, samples, wanted, notify))
            for name in wanted:
                entry["errors"].pop(name,None)
            save(path,state)
        try:
            compute(pending)
        except Exception as exc:
            # Preserve successful independent stages, including when a dictionary or SaT fails.
            if len(pending) == 1:
                entry["errors"][pending[0]] = f"{type(exc).__name__}: {exc}"
            else:
                for metric in pending:
                    try:
                        compute([metric])
                    except Exception as single:
                        entry["errors"][metric] = f"{type(single).__name__}: {single}"
            save(path,state)
    return state


def _reduce(rows, field):
    vals = [row[field] for row in rows if row.get(field) is not None]
    return {"n":len(vals), "mean":float(np.mean(vals)) if vals else None,
            "std":float(np.std(vals)) if vals else None, "median":float(np.median(vals)) if vals else None,
            "q025_q975":np.quantile(vals,[.025,.975]).tolist() if vals else [], "max":max(vals,default=None)}


def _delta(groups):
    means = {label:_reduce(rows,"perturbation") for label,rows in groups.items()}
    h, g = (means[label]["mean"] for label in CLASSES)
    value, reason, limit = delta_shift(h,g)
    return {"delta_shift":value,"delta_shift_abs":abs(value) if value is not None else None,
            "delta_shift_reason":reason,"delta_shift_limit":limit,"perturbation_means":means}


def _shift_stats(rows, cfg):
    idx = index_shuffle([{**r, "shuffle":r.get("shuffle")} for r in rows], seed=cfg["seed"],
                        epsilon=cfg["analysis"]["shuffle_epsilon"])
    return {**_delta({c:[r for r in rows if r["label"]==c] for c in CLASSES}),
            "kl_shuffle":idx["value"],"kl_shuffle_reason":idx["reason"],"index_shuffle":idx}


def aggregate(rows, cfg):
    groups = {c:[r for r in rows if r["label"]==c] for c in CLASSES}
    hist = tts_histogram(*([r["tts"] for r in group if r.get("tts") is not None] for group in groups.values()),
                         bins=cfg["analysis"]["bins"])
    main = {**_shift_stats(rows,cfg), "kl_tts":hist["profiles"][0]["value"], "tts_histogram":hist,
            "kl_tts_reason":hist["profiles"][0]["reason"], "tts_edges":hist["edges"]}
    for label, group in groups.items():
        main["phd_"+label] = _reduce(group,"phd")
        main["mle_"+label] = _reduce(group,"mle")
        main["mle_"+label]["by_k"] = {str(k):_reduce([{"value":e["value"]} for r in group
                    for e in r.get("mle_fit",{}).get("by_k",[]) if e["k"] == k],"value") for k in cfg["measurement"]["mle_k"]}
    profiles = sorted(set().union(*(r.get("shift_profiles",{}).keys() for r in rows)))
    alternatives = {}
    for name in profiles:
        if name == "main":
            alternatives[name] = {k:main[k] for k in ("delta_shift","delta_shift_abs","delta_shift_reason",
                                          "perturbation_means","kl_shuffle","kl_shuffle_reason","index_shuffle")}
            continue
        altered = [{**r, **{f:r.get("shift_profiles",{}).get(name,{}).get(f) for f in ("perturbation","shuffle")}}
                   for r in rows]
        alternatives[name] = _shift_stats(altered,cfg)
    return main, alternatives


def common_controls(rows, profiles, cfg):
    results = {}
    for metric, field in (("delta_shift","perturbation"),("kl_shuffle","shuffle")):
        results[metric] = {}
        for name in profiles:
            if name == "main" or (name=="fixed_density" and metric=="kl_shuffle"):
                continue
            subset = [r for r in rows if r.get(field) is not None and
                      r.get("shift_profiles",{}).get(name,{}).get(field) is not None]
            alt = [{**r,field:r["shift_profiles"][name][field]} for r in subset]
            def statistic(sample):
                if field=="shuffle":
                    return index_shuffle(sample,seed=cfg["seed"],epsilon=cfg["analysis"]["shuffle_epsilon"])["value"]
                return _delta({c:[r for r in sample if r["label"]==c] for c in CLASSES})["delta_shift"]
            results[metric][name] = {"members":[r["source_id"] for r in subset], "main":statistic(subset),
                                      "control":statistic(alt),
                                      "coverage":{c:sum(r["label"]==c for r in subset) for c in CLASSES}}
    return results


def summarize_tracks(run, cfg):
    from measurement.profiles import metric_profiles
    state = read(run/"measurement-status.json") if (run/"measurement-status.json").exists() else {}
    code = read(run/"code.json")
    summary = {"schema":2,"mode":cfg["mode"],"backend":cfg["backend"],"datasets":{},
               "protocol_id":cfg["protocol_id"], "git_head":code["git_head"],"code_sha256":code["sha256"],
               "profiles":metric_profiles(cfg,synthetic=cfg["backend"]=="synthetic"),
               "calibration_profiles":metric_profiles({},synthetic=False)}
    registry = {}
    for slug in cfg["datasets"]:
        dest = run/"datasets"/slug
        issues = read(dest/"prepare-status.json")["issues"] if (dest/"prepare-status.json").exists() else []
        meta = catalog()[slug]
        entry = {"name":meta["name"],"source":meta,"issues":issues,"statistics":{},"metrics":{},
                 "coverage":{},"status":"unavailable"}
        summary["datasets"][slug] = entry
        registry[slug] = None
        if not (dest/"manifest.json").exists():
            continue
        manifest = checked_manifest(dest)
        registry[slug] = manifest["manifest_sha256"]
        entry.update(status=manifest["status"],statistics=manifest["statistics"],
                     manifest_sha256=manifest["manifest_sha256"],sample_sha256=manifest["sample_sha256"],
                     source={**meta,**manifest["source"]})
        if manifest["status"] != "prepared":
            continue
        docs = [{**r, "source_id":slug+"/"+r["id"], "lang":r["language"],
                 "origin":"human" if r["label"]=="human" else "generated"} for r in manifest["documents"]]
        current = state.get(slug,{})
        for metric, digest in current.get("shards",{}).items():
            shard = dest/"observations"/(metric+".jsonl")
            if filehash(shard) != digest:
                raise ValueError(f"Damaged benchmark observations: {shard}")
            selected = [r for r in docs if not metric.startswith("phd_") or metric=="phd_"+r["label"]]
            for dst, obs in zip(selected,stream_jsonl(shard),strict=True):
                if any(obs[k] != dst[k] for k in ("source_id","origin","text_sha256")):
                    raise ValueError(f"Observation identity mismatch: {shard}")
                field = FIELDS[metric]
                dst[field] = obs[field]
                dst[field+"_reasons"] = obs["reasons"]
                for trace in ("dose","fixed_density_trace","public_lexical_trace"):
                    if trace in obs:
                        dst[trace] = obs[trace]
                if "fit" in obs:
                    dst[field+"_fit"] = obs["fit"]
                for k in ("window_coverage","token_coverage"):
                    if k in obs:
                        dst[k] = obs[k]
                for profile, detail in obs.get("shift_profiles",{}).items():
                    dst.setdefault("shift_profiles",{}).setdefault(profile,{})[field] = detail[field]
        for r in docs:
            r.update(perturb_shift=r.get("perturbation"),shuffle_shift=r.get("shuffle"))
        path = dest/"documents.jsonl"
        write_bytes(path,b"".join(canonical(row)+b"\n" for row in docs))
        entry.update(documents_sha256=filehash(path), requested_metrics=current.get("requested",[]),
                     observation_sha256=current.get("shards",{}), errors=current.get("errors",{}))
        entry["status"] = ("incomplete" if set(entry["requested_metrics"]) - entry["observation_sha256"].keys()
                           else "measured" if entry["requested_metrics"] else "prepared")
        entry["issues"].extend(f"{metric}: {reason}" for metric,reason in entry["errors"].items())
        entry["metrics"], entry["shift_profiles"] = aggregate(docs,cfg)
        entry["common_controls"] = common_controls(docs,entry["shift_profiles"],cfg)
        entry["language_metrics"] = {}
        for lang in sorted(set(r["lang"] for r in docs)):
            mono = [r for r in docs if r["lang"]==lang]
            if len(mono) == len(docs):
                entry["language_metrics"][lang] = {"same_as":"ALL"}
            else:
                metrics, profiles = aggregate(mono,cfg)
                entry["language_metrics"][lang] = {"metrics":metrics,"shift_profiles":profiles}
        for metric,field in FIELDS.items():
            groups = {c:[r for r in docs if r["label"]==c and
                         (not metric.startswith("phd_") or metric=="phd_"+c)] for c in CLASSES}
            counts = {c:sum(r.get(field) is not None for r in group) for c,group in groups.items()}
            entry["coverage"][metric] = {"selected":sum(map(len,groups.values())),"defined":sum(counts.values()),
                                         "by_class":{c:{"defined":counts[c],"selected":len(g)} for c,g in groups.items()}}
    save(run/"input-manifest.json",registry)
    summary["input_manifest_sha256"] = filehash(run/"input-manifest.json")
    summary["summary_sha256"] = hexdigest(canonical(summary))
    save(run/"summary.json",summary)
    return summary
