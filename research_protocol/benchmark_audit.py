"""Read-only cross-checks of frozen external tracks, including during a multi-track run."""
import argparse
from collections import Counter
import math
from pathlib import Path

from pipeline.io import canonical, filehash, hexdigest, identifier, read, save, write_bytes
from research_reproduction.benchmark import FIELDS, _observations
from research_reproduction.experiment import checked_config
from research_reproduction.sampling import checked_manifest, stream_jsonl
from research_reproduction.targets import METRICS, track_value
from .assessment import ensure, statistics


def same(x, y):
    return x is y if None in (x, y) else math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-14)


def verified_observations(dest, manifest, current):
    ensure(manifest["manifest_sha256"] == current["manifest_sha256"], "Observation provenance")
    data = []
    for sample, doc in zip(_observations(dest, manifest), manifest['documents'], strict=True):
        ensure(doc["split"] == "test", "Unexpected split")
        sha = hexdigest(sample.pop("text").encode())
        data.append(dict(doc, **sample, shift_profiles={}, reasons={}, text_digest=sha))
    ensure(len({r['source_id'] for r in data}) == len(data), "Duplicate external identity")
    for metric, checksum in current["shards"].items():
        field = FIELDS[metric]
        path = dest / "observations" / (metric + ".jsonl")
        ensure(filehash(path) == checksum, "Observation checksum " + metric)
        selected = [r for r in data if not metric.startswith("phd_") or "phd_" + r["label"] == metric]
        for doc, row in zip(selected, stream_jsonl(path), strict=True):
            ensure(all(doc[k] == row[k] for k in ("source_id", "origin", "text_sha256")), "Row identity")
            sig = row["measurement_signature"]
            ensure(doc.setdefault("measurement_signature", sig) == sig, "Inconsistent signature")
            doc[field] = row[field]
            doc["reasons"][field] = row["reasons"]
            if metric == 'kl_tts':
                t, w = row["token_coverage"], row["window_coverage"]
                ensure(t["input_sha256"] == doc["text_digest"] and
                       t["tokens_covered"] == t["n_tokens"] == w["n_tokens"], "Token identity")
                ensure(w["covered"] == (w["n_tokens"] if w["n_windows"] else 0), "Window coverage")
                doc.update(tokens=t["n_tokens"], windows=w["n_windows"])
            if metric == 'delta_shift':
                doc['dose'] = row.get('dose')
            for name, profile in row.get('shift_profiles', {}).items():
                detail = doc['shift_profiles'].setdefault(name, {"signature": profile["signature"]})
                ensure(detail["signature"] == profile["signature"], "Inconsistent profile")
                detail[field] = profile[field]
                if name == 'main':
                    ensure(same(detail[field], row[field]), "Main profile")
                    for channel, e in profile["e5_coverage"].items():
                        ensure(e["tokens_covered"] == e["n_tokens"], "Incomplete E5")
                        if channel == "original":
                            ensure(e["input_sha256"] == doc["text_sha256"], "E5 identity")
    ensure(len({r["measurement_signature"] for r in data}) == 1, "Multiple signatures")
    ensure(all(r['text_sha256'] == r.pop('text_digest') for r in data), "Text identity")
    return data


def eligibility(rows, stats, current, calc):
    idx = calc["n_index"]
    entry = dict(coverage={}, statistics=stats, observation_sha256=current["shards"],
                 metrics=dict(delta_shift_abs=abs(calc["delta"]) if calc["delta"] is not None else None,
                              kl_tts=calc["kl_tts"], kl_shuffle=calc["kl_shuffle"],
                              index_shuffle=dict(n_h=idx, n_g=idx)))
    for metric in METRICS:
        by_class = {}
        for label in ('human', 'machine'):
            group = [r for r in rows if r["label"] == label]
            by_class[label] = dict(selected=len(group), defined=sum(r[FIELDS[metric]] is not None for r in group))
        entry["coverage"][metric] = dict(by_class=by_class)
    return {m: track_value(entry, m) for m in METRICS}


def check_summary(source, slug, metrics):
    if not (source / "summary.json").is_file():
        return False
    summary = read(source / "summary.json")
    sha = summary.pop("summary_sha256")
    ensure(hexdigest(canonical(summary)) == sha, "Benchmark summary hash")
    official = summary["datasets"][slug]
    for key, name in (("kl_tts", "kl_tts"), ("delta", "delta_shift"), ("kl_shuffle", "kl_shuffle")):
        ensure(same(metrics["ALL"][key], official["metrics"][name]), "Benchmark summary mismatch " + key)
    return True


def inspect(run, slug, current, registration, dest, profiles=True):
    cfg = checked_config(run)
    ensure(cfg["selection"] == "official-ru-en-v2" and cfg["mode"] == "research"
           and cfg["backend"] == "live" and cfg["seed"] == 42 and cfg["per_class"] == 500
           and cfg["analysis"]["bins"] == 12 and cfg["analysis"]["pseudocount"] == 0.5
           and cfg["analysis"]["shuffle_epsilon"] == 1e-10 and slug in cfg["datasets"], "Profile")
    folder = run / "datasets" / slug
    manifest = checked_manifest(folder)
    ensure(manifest["manifest_sha256"] == registration and manifest["dataset"] == slug, "Registration " + slug)
    rows = verified_observations(folder, manifest, current)
    target = dest / "observations.jsonl"
    content = b"".join(canonical(r) + b"\n" for r in rows)
    ensure(not target.exists() or filehash(target) == hexdigest(content), "Changed external observations")
    if not target.exists():
        write_bytes(target, content)
    metrics = dict(ALL=statistics(rows))
    for language in sorted({r["lang"] for r in rows}):
        mono = [r for r in rows if r["lang"] == language]
        metrics[language.upper()] = metrics['ALL'] if len(mono) == len(rows) else statistics(mono)
    checks = eligibility(rows, manifest["statistics"], current, metrics["ALL"])
    reasons = {name: v["reason"] for name, v in checks.items() if v["reason"] is not None}
    result = dict(source=run.name, dataset=slug, manifest_sha256=registration, sample_sha256=manifest["sample_sha256"],
                  observations_sha256=filehash(target), measurement_signature=rows[0]['measurement_signature'],
                  config_sha256=filehash(run / 'config.json'), code_sha256=filehash(run / 'code.json'),
                  checked_summary=check_summary(run, slug, metrics), metrics=metrics, eligibility=checks,
                  exclusions=reasons, duplicates=len(rows)-len({r['text_sha256'] for r in rows}),
                  counts=dict(Counter(r['lang'] + '/' + r['label'] for r in rows)),
                  groups={k:len({r[k] for r in rows if r.get(k) is not None})
                          for k in ('topic_id', 'source_group_id')},
                  coverage={k: sum(row[k] for row in rows) for k in ('tokens', 'windows')},
                  by_profile={"main":metrics["ALL"]})
    if profiles:
        for name in sorted(set(rows[0]["shift_profiles"]) - {'main'}):
            result["by_profile"][name] = statistics(rows, name)
    save(dest / ("summary.json" if profiles else "primary.json"), result)
    return result


def display(out):
    m = out["metrics"]["ALL"]
    print(out["dataset"], m["n"], m["valid_tts"],
          *(round(m[k], 6) if m[k] is not None else '-' for k in ('kl_tts', 'delta', 'kl_shuffle', 'wasserstein')),
          'duplicates', out['duplicates'], 'checked' if out["checked_summary"] else 'preliminary',
          out["exclusions"] or "eligible", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", nargs='+')
    parser.add_argument("--registered", nargs='+', required=True)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--only", nargs='+')
    args = parser.parse_args()
    base = args.root / 'external/runs'
    registry = {}
    for key in args.registered:
        for folder in sorted((base / identifier(key) / 'datasets').iterdir()):
            if (folder / 'manifest.json').exists():
                info = checked_manifest(folder)
                sha = info['manifest_sha256']
                ensure(registry.setdefault(info['dataset'], sha) == sha, "Conflicting registration")
    seen = set()
    for key in args.runs:
        run = base / identifier(key)
        for slug, current in read(run / 'measurement-status.json').items():
            if args.only and slug not in args.only:
                continue
            ensure(slug not in seen, "Duplicate external comparison")
            seen.add(slug)
            if set(current['shards']) != set(FIELDS) or current['errors']:
                print(slug, 'incomplete', sorted(current['errors']), flush=True)
                continue
            out = inspect(run, slug, current, registry[slug], args.root / 'assessment/external' / identifier(slug),
                          profiles=not args.primary_only)
            display(out)


if __name__ == '__main__':
    main()
