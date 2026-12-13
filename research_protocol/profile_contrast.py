"""Diagnose source, language and concentration effects on the unchanged official observations."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
from measurement.statistics import index_shuffle
from pipeline.io import filehash, identifier, lock, save, read
from .assessment import ensure, statistics
from .uncertainty import load


def masses(rows, info):
    selected = {(r["source_id"], r["origin"]) for r in info["members"]}
    cells = {}
    for lang in ("ru", "en"):
        cells[lang] = {}
        for origin in ("human","generated"):
            x = [r for r in rows if r["lang"]==lang and r["origin"]==origin and
                 (r["source_id"],r["origin"]) in selected]
            if x:
                v = np.array([r["shuffle"] for r in sorted(x, key=lambda a:a["source_id"])])
                cells[lang][origin] = v + info["epsilon"]
    cells = {k:v for k,v in cells.items() if v}
    # The published operator normalises globally, before language-specific alignment.
    hp = sum(v["human"].sum() for v in cells.values())
    gq = sum(v["generated"].sum() for v in cells.values())
    direct = between = h_shape = g_shape = variance = 0.
    details = {}
    for lang, v in cells.items():
        p,q = v["human"]/hp,v["generated"]/gq
        n = len(p)
        ensure(len(q)==n,"Class mismatch after index selection")
        P,Q = p.sum(),q.sum()
        u,w = p/P,q/Q
        a = float(P * np.log(P/Q))
        b = float(P * (u*np.log(n*u)).sum())
        c = float(-P * np.mean(np.log(n*w)))
        direct += float(np.sum(p*np.log(p)) - P*np.mean(np.log(q)))
        between += a
        h_shape += b
        g_shape += c
        variance += (float(np.sum((p-p.mean())**2)*np.sum((np.log(q)-np.log(q).mean())**2)/(n-1))
                     if n>1 else 0.)
        details[lang] = dict(n=n, mass_h=float(P),mass_g=float(Q),between=a,h_shape=b,g_shape=c)
    ensure(math.isclose(direct,between+h_shape+g_shape,abs_tol=1e-12),"Decomposition identity")
    observed = [a["value"] for a in info["alignments"]]
    return dict(mean_random=direct,between=between,h_shape=h_shape,g_shape=g_shape,parts=details,
                sd_random=math.sqrt(variance),official_median=info["value"],empirical_mean=float(np.mean(observed)),
                fraction_zero={k:x["zero_fraction"] for k,x in info["raw"].items()})


def composition(rows):
    bylang = {l:{} for l in ("ru","en")}
    for l in bylang:
        for origin in ('human','generated'):
            values = [r["perturbation"] for r in rows if r['lang']==l and r['origin']==origin
                      and r["perturbation"] is not None]
            ensure(len(values) and min(values)>=0 and sum(values)>0,"Undefined lexical shift")
            bylang[l][origin]=(len(values),float(np.mean(values)))
    def d(w):
        a,b = [w * bylang["ru"][k][1]+(1-w)*bylang["en"][k][1] for k in ('human','generated')]
        return math.log(a/b)
    shares = {k: bylang['ru'][k][0]/(bylang['ru'][k][0]+bylang['en'][k][0]) for k in bylang['ru']}
    return dict(equal_language=d(.5), human_language_shares=d(shares["human"]),
                machine_language_shares=d(shares["generated"]),shares_ru=shares,observed=bylang)


def diagnose(rows, ref):
    stats = statistics(rows)
    for k in ('delta','kl_shuffle','kl_tts','wasserstein'):
        ensure(math.isclose(stats[k],ref[k],abs_tol=1e-12), "Changed official "+k)
    info = index_shuffle(rows)
    shape = masses(rows,info)
    signed = stats['forward']-stats['reverse']
    ensure(math.isclose(abs(signed),stats['kl_tts'],abs_tol=1e-12),"KL sign")
    tts = {key:stats[key] for key in ('mean_tts','kl_tts','forward','reverse','jsd','wasserstein')}
    x = np.asarray([r["tts"] for r in rows if r["origin"]=='human'],dtype=float)
    y = np.asarray([r["tts"] for r in rows if r["origin"]=='generated'],dtype=float)
    ensure(np.isfinite(x).all() and np.isfinite(y).all(), "Incomplete TTS")
    tts.update(signed_difference=signed,
               standard_deviations=[float(a.std(ddof=1)) for a in (x,y)],
               quantiles=[np.quantile(a,[.1,.5,.9]).tolist() for a in (x,y)])
    return dict(n=stats["n"],delta=stats["delta"],tts=tts,shuffle=shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--format',choices=('whole','segments'),default='whole')
    opt = parser.parse_args()
    os.umask(0o077)
    for name in opt.names:
        source = opt.root/'assessment'/identifier(name)/opt.format
        dest = opt.root/'assessment/profile-v1'/name/opt.format
        rows, summary = load(source)
        identity = {r["measurement_signature"] for r in rows}
        ensure(len(identity)==1,"Multiple signatures")
        out = dict(run=name,representation=opt.format,code=filehash(Path(__file__)),
                   measurement_signature=identity.pop(),observations_sha256=summary["observations_sha256"],
                   composition=composition(rows),scopes={})
        for lang in ("ALL","RU","EN"):
            obs = [r for r in rows if lang=="ALL" or r['lang'].upper()==lang]
            z = diagnose(obs,summary['metrics'][lang])
            out["scopes"][lang] = z
            t,f = z["tts"],z["shuffle"]
            print(name[:8],lang,'TTS',*[round(s,4) for s in (*t['mean_tts'],*t['standard_deviations'],
                  t['forward'],t['reverse'],t['jsd'])],'K',*[round(f[k],5) for k in
                  ('official_median','mean_random','between','h_shape','g_shape')],flush=True)
        print('observed/equal language',round(out["scopes"]["ALL"]["delta"],6),
              round(out["composition"]["equal_language"],6),flush=True)
        target = dest/'summary.json'
        with lock(dest/'.lock'):
            if target.is_file():
                ensure(read(target)==out, "Change the diagnostic version")
            else:
                save(target,out)


if __name__ == '__main__':
    main()
