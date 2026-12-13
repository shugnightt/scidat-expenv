"""Separate full-panel, same-language and same-size comparisons with registered external tracks."""
import argparse
from pathlib import Path
import math
import os

import numpy as np

from pipeline.io import filehash, identifier, read, save, lock
from research_reproduction.sampling import checked_manifest
from .assessment import ensure, statistics
from .uncertainty import load, population, SCORES

TRACKS = ("autex23-eng", "gpt2", "hc3", "iberautex", "llmtrace-en", "llmtrace-ru", "mage",
          "mgt1-mono", "mgt1-multi", "outfox", "semeval24-mono", "semeval24-multi", "tweepfake")


def triple(record):
    keys = ('kl_tts','delta','kl_shuffle')
    return [abs(record[k]) if record[k] is not None else None for k in keys]


def same(a,b):
    return all((x is y if x is None or y is None else math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-11))
               for x,y in zip(triple(a),triple(b),strict=True))


def matrix(folder, prefix='', adaptive=False):
    info = read(folder/'summary.json')
    ensure(filehash(folder/'draws.npz')==info["draws_sha256"],"Draws changed")
    with np.load(folder/'draws.npz',allow_pickle=False) as m:
        names = ('adaptive_tts',*SCORES[1:]) if adaptive else SCORES
        return np.column_stack([m[prefix+k] for k in names])


def frequency(ours, other):
    gap = np.asarray(other)-np.asarray(ours)
    ok = np.isfinite(gap).all(axis=1)
    win = gap[ok] > 0
    return dict(n=int(ok.sum()),trials=len(gap),joint=int(win.all(axis=1).sum()),
                individual=win.sum(axis=0).tolist())


def external(root, which):
    base = root/'external/runs'
    registry = {}
    if which == 'redraw':
        for slug in TRACKS:
            registry[slug] = base/('redraw-'+slug+'-20261213-v1')/'datasets'/slug
    else:
        for name in ('registered-official-a-v1','registered-official-b-v1'):
            for path in (base/name/'datasets').glob('*/manifest.json'):
                ensure(path.parent.name not in registry, "Repeated track")
                registry[path.parent.name] = path.parent
    ensure(set(registry)==set(TRACKS),"Frozen registry changed")
    results = {}
    for slug, path in registry.items():
        folder = root/'assessment'/which/slug
        src = folder/'primary.json'
        if not src.is_file():
            src = folder/'summary.json'
        if not src.is_file():
            continue
        r = read(src)
        ensure(filehash(folder/'observations.jsonl') == r["observations_sha256"], "External rows changed")
        sample = checked_manifest(path)
        ensure(sample["manifest_sha256"] == r["manifest_sha256"] and sample['dataset']==r['dataset']==slug and
               sample["seed"] == (42 if which=='external' else 20261213), "Wrong track or draw")
        langs = {k.split('/')[0] for k in r['counts']}
        ensure(len(langs)==1 and r["metrics"]["ALL"]["n"]==[500,500], "Unexpected external counts")
        results[slug] = dict(trio=triple(r["metrics"]["ALL"]), language=next(iter(langs)).upper(),
                             excluded=r["exclusions"], complete=r['checked_summary'], track_sha256=filehash(src),
                             n_tts=r["metrics"]["ALL"]["valid_tts"], reference_sha256=r['observations_sha256'],
                             signature=r['measurement_signature'])
    return results


def contrast(root, refs, source, arm, scheme, fmt):
    dest = root/'assessment/uncertainty'/identifier(scheme)/fmt
    data, original = load(root/'assessment'/identifier(arm)/fmt)
    parents = population(root, arm)
    output = dict(input_sha256=original['observations_sha256'], panels={})
    signatures = {r['measurement_signature'] for r in data}
    for scope in ('ALL','EN','RU'):
        folder = dest/scope
        config = read(folder/'summary.json')
        info = config['arms'][arm]
        obs = [d for d in data if scope=='ALL' or d["lang"].upper()==scope]
        expected = sorted(i for i, record in parents.items()
                          if scope == 'ALL' or record['lang'].upper() == scope)
        ensure(config['parents'] == expected and config['scope']==scope and config['fmt']==fmt and
               info['input_sha256']==original['observations_sha256'] and
               same(statistics(obs),info['point']) and same(info['point'],original['metrics'][scope]),
               "Use a bootstrap of this full official population, without intersection losses")
        prefix = str(config['names'].index(arm))+'_'
        fixed, flex = (matrix(folder,prefix,adaptive=x) for x in (False,True))
        ours = triple(info['point'])
        panel = dict(ours=ours,n=info["point"]["n"], n_tts=info["point"]["valid_tts"], parents=len(expected),
                     uncertainty_sha256=filehash(folder/'summary.json'), eligible=0,all_defined=0,
                     comparable_wins=[],all_wins=[],individual=[0,0,0],details={})
        for slug, ref in sorted(refs.items()):
            if scope not in ('ALL',ref["language"]):
                continue
            ensure(signatures=={ref['signature']}, "Different measurement signatures: "+slug)
            theirs = ref["trio"]
            if None in theirs or None in ours:
                panel["details"][slug] = None
                continue
            panel['all_defined'] += 1
            win = [a<b for a,b in zip(ours,theirs,strict=True)]
            if all(win):
                panel['all_wins'].append(slug)
            if not ref['excluded']:
                panel['eligible'] += 1
                panel['individual']=[n+int(t) for n,t in zip(panel['individual'],win,strict=True)]
                if all(win):
                    panel['comparable_wins'].append(slug)
            entry = dict(beats=win, differences=[b-a for a,b in zip(ours,theirs,strict=True)],
                         fixed=frequency(fixed,theirs), adaptive=frequency(flex,theirs))
            if fmt=='whole' and source=='external':
                size = info["point"]["n"][0]
                small = root/'assessment/uncertainty'/('same-size-'+slug+'-v1')/slug/str(size)
                if size not in (30,60):
                    small = root/'assessment/uncertainty'/('replication-size-'+slug+'-v1')/slug/str(size)
                if (small/'summary.json').is_file():
                    meta = read(small/'summary.json')
                    ensure(meta["input_sha256"]==ref['reference_sha256'] and meta['n']==size and
                           meta["benchmark"]==slug,"Small comparison mismatch")
                    entry['external_draws_sha256'] = filehash(small/'summary.json')
                    entry["same_size"] = frequency(ours, matrix(small,adaptive=True))
            panel["details"][slug] = entry
        output["panels"][scope] = panel
        print(arm,fmt,source,scope,'strict',len(panel["comparable_wins"]),panel["eligible"],
              'all',len(panel['all_wins']),panel['all_defined'],'individual',panel['individual'],
              panel["comparable_wins"],flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('study')
    parser.add_argument('uncertainty')
    parser.add_argument('arms',nargs='+')
    parser.add_argument('--format',choices=('whole','segments'),default='whole')
    parser.add_argument('--source',choices=('external','redraw'),default='external')
    parser.add_argument('--require-checked',action='store_true')
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    os.umask(0o077)
    dest = root/'assessment/contrasts'/identifier(opt.study)
    ensure(len(set(opt.arms))==len(opt.arms), "Repeated candidate")
    with lock(dest/'.lock'):
        records = external(root,opt.source)
        ensure(records, "No reference data")
        final = len(records)==len(TRACKS) and all(t['complete'] for t in records.values())
        ensure(not opt.require_checked or final,"Finish archive verification first")
        output = dict(format=opt.format,source=opt.source,tracks=records,arms={},
                      complete=final,missing=sorted(set(TRACKS)-set(records)),code=filehash(Path(__file__)))
        for arm in opt.arms:
            output["arms"][arm] = contrast(root, records, opt.source, arm, opt.uncertainty, opt.format)
        target = dest/'summary.json'
        if target.exists():
            ensure(read(target)==output, "Use a new analysis ID for a different state")
        else:
            save(target,output)


if __name__ == '__main__':
    main()
