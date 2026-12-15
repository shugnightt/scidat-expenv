"""Rebuild the three outcomes from verified full documents and every released SaT segment."""
import argparse
from collections import Counter
import csv
from io import StringIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def statistics(rows, profile="main"):
    from measurement.statistics import tts_histogram, delta_shift, index_shuffle
    records = [dict(r, **{key: r['shift_profiles'][profile].get(key)
                           for key in ('perturbation', 'shuffle')}) if profile != 'main' else r for r in rows]
    sides = [[r for r in records if r['origin'] == group] for group in ('human', 'generated')]
    valid = lambda key: [[r[key] for r in group if r.get(key) is not None] for group in sides]
    count = lambda key: [len(g) for g in valid(key)]
    t = tts_histogram(*valid('tts'), bins=12)
    means = [float(np.mean(z)) if z else None for z in valid('perturbation')]
    delta = delta_shift(*means)[0]
    idx = index_shuffle(records, seed=42, epsilon=1e-10)
    p = t['profiles'][0]
    result = dict(n=list(map(len, sides)), valid_tts=count('tts'), valid_delta=count('perturbation'),
                  valid_shuffle=count('shuffle'), n_index=idx['n_h'],
                  parents=[len({r['pair_id'] for r in g}) for g in sides] if rows and 'pair_id' in rows[0] else None,
                  delta=delta, means=means, kl_tts=p['value'], kl_shuffle=idx['value'],
                  shuffle_interval=[idx.get('low'), idx.get('high')], forward=p['forward'], reverse=p['reverse'],
                  jsd=p['jsd'], wasserstein=t['wasserstein'], small_alpha=t['profiles'][1]['value'],
                  edges=t['edges'], mean_tts=[float(np.mean(z)) if z else None for z in valid('tts')])
    return result


def pack(row, pair_id, quintile, ordinal=0, official=True):
    keep = ('source_id', 'origin', 'text_sha256', 'lang', 'tts', 'phd', 'mle', 'perturbation',
            'shuffle', 'status', 'reason', 'measurement_signature')
    compact = {key: row.get(key) for key in keep}
    profiles = {name: {k: profile.get(k) for k in ('perturbation', 'shuffle', 'signature')}
                for name, profile in row["shift_profiles"].items()}
    return dict(compact, pair_id=pair_id, quintile=quintile, ordinal=ordinal,
                official=official, shift_profiles=profiles, windows=row["window_coverage"]["n_windows"],
                tokens=row["token_coverage"]["n_tokens"])


def reconcile_full(calc, ref):
    """Apply the paired analysis eligibility rule only to a whole-text release."""
    n = ref["n_pairs"]
    ensure(calc["n"] == [n,n], "Pair inventory")
    keys = [("kl_tts","kltts"),("delta","delta_shift"),("kl_shuffle","klshuffle_index"),
            ("forward","kl_h_to_g"),("reverse","kl_g_to_h"),("wasserstein","wasserstein_tts")]
    if n < 2:
        reason = "fewer_than_two_pairs" if n else "no_eligible_pairs"
        ensure(ref["reason"] == reason and all(ref[k] is None for _,k in keys), "Small-scope rule")
        calc.update({key:None for key,_ in keys})
        calc.update(reason=reason, jsd=None, small_alpha=None, shuffle_interval=[None,None])
        return
    for key, field in keys:
        x,y = calc[key],ref[field]
        if x is None or y is None:
            ensure(x is y, "Availability mismatch in "+key)
        else:
            ensure(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-14), key)


def report(rows, out, paths, full=None):
    from pipeline.io import canonical, filehash, save, write_bytes
    ensure(len({r['measurement_signature'] for r in rows}) == 1, 'Multiple signatures')
    ensure(len(rows) == len({(r['source_id'], r['origin']) for r in rows}), 'Duplicate rows')
    target = out / 'observations.jsonl'
    write_bytes(target, b''.join(canonical(r) + b'\n' for r in rows))
    summary = {'input': paths, 'observations_sha256': filehash(target), 'metrics': {},
               'coverage': {k: sum(row[k] for row in rows) for k in ('tokens', 'windows')}}
    for scope in ('ALL', 'RU', 'EN'):
        group = [r for r in rows if r['official'] and (scope == 'ALL' or r['lang'].upper() == scope)]
        calc = statistics(group)
        if full is not None:
            ref = next(x for x in full if x["scope"] == scope)
            reconcile_full(calc, ref)
        summary['metrics'][scope] = calc
        print(scope, calc['n'], "parents", calc['parents'], "TTS, signed shift, shuffle, W1",
              [round(calc[k], 6) if calc[k] is not None else None
               for k in ('kl_tts', 'delta', 'kl_shuffle', 'wasserstein')], flush=True)
    save(out / "summary.json", summary)
    return summary


def whole(archive, checkout, out):
    from pipeline.analysis import validate
    from pipeline.io import filehash
    from pipeline.segment_source import open_parent, documents
    with open_parent(archive) as parent:
        doc = documents(parent)
        settings = parent.conditions['settings']
        for name, checksum in parent.conditions['implementation'].items():
            ensure(filehash(checkout / name) == checksum, 'Different implementation ' + name)
        meta = {r["source_id"]: r for r in parent.json("cohort.json")}
        inputs = {r['source_id']: r for r in parent.json('input/manifest.json')['documents']}
        members = {r['source_id']: r for r in csv.DictReader(
            StringIO(parent.bytes('tables/memberships.csv').decode('utf-8-sig')))}
        chosen = {d["source_id"] for d in doc}
        ensure(chosen == {k for k, r in members.items() if r['status'] == 'ok'}, 'Membership')
        results = []
        for r in parent.json("measurements.json"):
            sid = r['source_id']
            validate(r, meta[sid])
            ensure(r['token_coverage']['input_sha256'] == r['text_sha256'], "Token coverage mismatch")
            results.append(pack(r, sid, inputs[sid]["quintile"], official=sid in chosen))
        ensure(Counter(r['pair_id'] for r in results) ==
               Counter({k: 2 for k, r in meta.items() if r['status'] == 'ok'}), 'Loss before balancing')
        print('full, verified', parent.run_id, len(chosen), 'of', len(inputs), 'parents', flush=True)
        report(results, out, parent.lineage, parent.json("tables/summary.json"))
    return settings, inputs


def segment_records(folder):
    with zipfile.ZipFile(folder / 'segments.zip') as archive:
        rows = lambda name: [json.loads(x) for x in archive.read(name + '.jsonl').splitlines()]
        parents = {p["parent_document_id"]: p for p in rows("parents")}
        segments = rows("segments")
        links = rows("segments-manifest")
    return parents, segments, links


def parts(archive, checkout, workspace, target, settings, inputs, validate_cache=None):
    from measurement.engine import measure
    from pipeline.analysis import validate
    from pipeline.io import hexdigest, read, save
    from pipeline.iteration import frozen
    from pipeline.segments import verify_release
    from pipeline.segment_source import open_parent, documents

    sid = archive.stem + '-gt5000-sat-v1'
    directory = workspace / 'exports/segments' / sid
    command = [sys.executable, "-B", "run.py"]
    if not directory.exists():
        subprocess.run(command + ['segment', '--parent', str(archive), '--segmentation-id', sid,
                                  '--workspace', str(workspace)], check=True, cwd=checkout)
    subprocess.run(command + ['verify-segments', '--parent', str(archive), '--release', str(directory)],
                   check=True, cwd=checkout)
    with open_parent(archive) as parent:
        receipt = verify_release(directory, parent, documents(parent), expected_id=sid)
    ensure(receipt["boundary"] == "verified_segments_ready" and not receipt["empty_output"], "No segments")
    frozen(target / 'source.json', dict(receipt=receipt, settings=settings))
    parents, segments, links = segment_records(directory)
    samples, identity = [], {}
    for text, link in zip(segments, links, strict=True):
        parent = parents[link['parent_document_id']]
        key = text["segment_id"]
        ensure(key == link['segment_id'] and key not in identity
               and link['sha256'] == hexdigest(text["text"].encode())
               and text["lang"] == parent["lang"] and text["label"] == parent["label"], "Segment identity")
        samples.append(dict(source_id=key, origin=parent["origin"], text=text["text"], lang=text["lang"]))
        identity[key] = (parent["source_id"], link['ordinal'], parent["origin"], link["sha256"],
                         len(text["text"]))
    ensure(len(samples) == receipt["segments"], "Unaccounted segments")
    print("segment input", len(samples), Counter((s['lang'], s['origin']) for s in samples), flush=True)
    last = -1e20

    def progress(stage, done=0, total=0, **kwargs):
        nonlocal last
        if time.monotonic() - last >= 20 or done == total:
            last = time.monotonic()
            print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), stage, done, total,
                  kwargs.get('operation'), flush=True)

    previous = None if validate_cache is None else validate_cache(parents, segments, links, samples)
    observations = measure(samples, target, settings, progress=progress, previous=previous)
    result = []
    ensure(len(observations) == len(samples), "Segment measurement loss")
    for record in observations:
        pid, order, origin, sha, length = identity[record["source_id"]]
        ensure(record["text_sha256"] == sha and record["origin"] == origin, "Segment provenance")
        validate(record, dict(lang=inputs[pid]['lang'], source_sha256=sha, article_sha256=sha,
                              source_chars=length, generated_chars=length))
        result.append(pack(record, pid, inputs[pid]['quintile'], order))
    save(target / 'measurements.json', observations)
    report(result, target, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('run')
    parser.add_argument('--whole-only', action='store_true')
    parser.add_argument('--serial-supplement', action='store_true',
                        help='Use the verified V57 release with the omitted opening journals')
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    checkout = (root / "code" / args.run).resolve(strict=True)
    ensure(checkout.parent == (root / 'code').resolve(), "Unexpected checkout")
    sys.path.insert(0, str(checkout))
    import run
    from pipeline.io import identifier, lock
    run.runtime_environment(False)
    os.umask(0o077)
    workspace = root / 'lab'
    name = identifier(args.run)
    archive = workspace / 'exports' / (name + '.zip')
    dest = root / 'assessment' / name
    with lock(root / 'checks' / (name + '-assessment.lock')):
        if args.serial_supplement:
            from .serial_release import certified
            archive = certified(root, name)
        settings, inputs = whole(archive, checkout, dest / 'whole')
        if not args.whole_only:
            parts(archive, checkout, workspace, dest / 'segments', settings, inputs)


if __name__ == '__main__':
    main()
