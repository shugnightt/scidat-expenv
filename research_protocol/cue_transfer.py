"""Whole-text and segment cue transfer. No word identities learned by these models."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import re
import unicodedata

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from measurement.bootstrap import BOOTSTRAP_SEED, ORIGINS, draws_for
from pipeline.io import filehash, hexdigest, identifier, lock, read
from pipeline.segment_source import open_parent
from .assessment import segment_records
from .paired_grid import members, verify_group
from .replication import CONTROL, FRESH, PILOT, REFERENCE, ensure, seal
from .uncertainty import bands, load

DEV = (REFERENCE, PILOT)
TEST = (CONTROL, FRESH)
REPS = 2000
GROUPS = {
    "extent": ("chars", "words"),
    "type": ("token_letters", "split_rate", "long", "mixed", "acronym"),
    "numbers": ("digit_chars", "numeric", "years", "decimal", "percent"),
    "reference": ("bracket_num", "bracket_open", "names", "parenthetical", "attribution"),
    "punctuation": ("emdash", "endash", "hyphen", "ascii_quotes", "curly_quotes",
                    "semicolon", "colon", "comma", "period", "thin"),
    "stance": ("first", "second", "demonstrative", "recommend", "past", "conditional"),
    "continuity": ("adjacent", "distant", "local_diversity", "repeat_bigram"),
}

# Surface markers with different linguistic coverage in each language.
# These are not morphological analyses, named-entity annotations or genre labels.
MARKERS = {
    "en": {
        "first": "i me my mine myself we us our ours ourselves",
        "second": "you your yours yourself yourselves",
        "demonstrative": "this these that those",
        "recommend": "should must need needs necessary advisable recommend recommended",
        "past": "was were had did",
        "conditional": "if would could might unless",
        "attribution": "according reported reports found observed shown cited described proposed",
    },
    "ru": {
        "first": "я мне меня мной мой моя мои мы нами нам нас наш наша наши наше нашей нашего наших",
        "second": "ты тебя твой вы вас вам вами ваш ваша ваше ваши",
        "demonstrative": "этот эта это эти этого этой этих таким такая такой такие те тот та то",
        "recommend": "нужно надо необходимо следует рекомендовано рекомендуется должны должен",
        "past": "был была были было",
        "conditional": "если бы возможно мог могла могли",
        "attribution": "согласно данным авторы отмечают показано установлено выявлено описано предложено сообщают",
    },
}
LEX = {l:{k:set(v.split()) for k,v in m.items()} for l,m in MARKERS.items()}
CHAR_GROUPS = dict(emdash="—", endash="–", hyphen="-", ascii_quotes='"', curly_quotes="“”„«»",
                   semicolon=";", colon=":", comma=",", period=".", thin="\u00a0\u2009\u202f")
REGEXES = {
    "years": r"(?<!\d)(?:1[89]|20)\d{2}(?!\d)",
    "decimal": r"\b\d+[.,]\d+\b",
    "percent": r"[%‰]",
    "bracket_num": r"\[\s*\d+",
    "bracket_open": r"\[",
    "parenthetical": r"\(",
    "names": r"(?<!\w)(?:[A-ZА-ЯЁ]\.\s*){1,2}[A-ZА-ЯЁ][a-zа-яё]{2,}\b",
}


def features(text, lang, tokens):
    seq = re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text))
    words = [x.casefold() for x in seq]
    n, size = len(seq), len(text)
    ensure(n >= 1 and tokens > 0, "Empty document")
    f = dict(chars=size, words=n, token_letters=sum(map(len,seq))/n, split_rate=tokens/n,
             long=sum(len(z)>=10 for z in seq)/n,
             mixed=sum(any(c.isalpha() for c in z) and any(c.isdigit() for c in z) for z in seq)/n,
             acronym=sum(len(z)>=2 and z.isalpha() and z.isupper() for z in seq)/n,
             numeric=sum(z.isdecimal() for z in seq)/n, digit_chars=sum(c.isdigit() for c in text)/size)
    f.update({k:sum(text.count(c) for c in group)/size for k,group in CHAR_GROUPS.items()})
    f.update({k:len(re.findall(pattern, text))/n for k,pattern in REGEXES.items()})
    freq = Counter(words)
    f.update({k:sum(freq[z] for z in lex)/n for k,lex in LEX[lang].items()})
    windows = [words[i:i+100] for i in range(0,n-99,100)] or [words]
    sets = [set(x for x in block if len(x)>=5 and x.isalpha()) for block in windows]
    def overlap(step):
        seq = [len(a&b)/max(1,len(a|b)) for a,b in zip(sets,sets[step:])]
        return sum(seq)/len(seq) if seq else 0.0
    f.update(adjacent=overlap(1), distant=overlap(3),
             local_diversity=sum(len(set(x))/len(x) for x in windows)/len(windows),
             repeat_bigram=1-len(set(zip(words,words[1:])))/max(1,n-1))
    ensure(set(f) == {k for group in GROUPS.values() for k in group}, "Feature list drift")
    return f


def feature_rows(root, name, fmt):
    target = root/"assessment"/name/fmt
    obs, summary = load(target)
    base = root/"lab/exports"
    with open_parent(base/(name+".zip")) as parent:
        ensure(parent.run_id == name and not parent.conditions["synthetic"], "Not a live corpus")
        key = dict(archive=parent.lineage, observations=summary["observations_sha256"])
        if fmt == "whole":
            ensure(parent.lineage == summary["input"], "Archive changed")
            people = {r["source_id"]:r for r in parent.json("cohort.json")}
            def get(r):
                row = people[r["pair_id"]]
                return parent.bytes(row["source_path" if r["origin"]=="human" else "article_path"]).decode()
        else:
            folder = base/"segments"/(name+"-gt5000-sat-v1")
            key["segments"] = filehash(folder/"segments.zip")
            ensure(read(target/"source.json")["receipt"] == summary["input"], "Release changed")
            parents, texts, links = segment_records(folder)
            segments = {}
            for s,l in zip(texts,links,strict=True):
                p = parents[l["parent_document_id"]]
                ensure(s["segment_id"]==l["segment_id"] and s["lang"]==p["lang"]
                       and hexdigest(s["text"].encode())==l["sha256"], "Segment changed")
                segments[(s["segment_id"], p["source_id"], p["origin"], l["ordinal"])] = s["text"]
            ensure(len(segments)==len(texts)==len(obs), "Missing segment")
            def get(r):
                return segments[(r["source_id"],r["pair_id"],r["origin"],r["ordinal"])]
        for row in obs:
            text = get(row)
            ensure(hexdigest(text.encode()) == row["text_sha256"], "Different input")
            row["cues"] = features(text, row["lang"], row["tokens"])
    print("verified", name, fmt, len(obs), flush=True)
    return obs, key


def panel(root, names, fmt):
    parents, manifest = members(root, list(names))
    chosen = {p["source_id"] for p in parents}
    roster, cells = {}, {}
    for name in names:
        rows, roster[name] = feature_rows(root, name, fmt)
        roster[name].update({k:manifest["arms"][name][k] for k in ("input","assigned","official")})
        cells[name] = [r for r in rows if r["pair_id"] in chosen]
    verify_group(list(cells.values()), parents, fmt, manifest["signature"])
    return parents, cells, roster


def logistic(x, y, weights):
    weights = weights/weights.sum()*len(y)
    mean = np.average(x, axis=0, weights=weights)
    std = np.sqrt(np.average((x-mean)**2, axis=0, weights=weights))
    std[std<1e-12] = 1.0
    z = np.column_stack((np.ones(len(y)), (x-mean)/std))

    def loss(b):
        margins = z@b
        norm = b.copy()
        norm[0] = 0
        objective = (np.logaddexp(0,margins) - y*margins)@weights + 0.5*norm@norm
        return objective, z.T@((expit(margins)-y)*weights)+norm

    fit = minimize(loss,np.zeros(z.shape[1]),method="L-BFGS-B",jac=True,
                   options=dict(maxiter=1000,ftol=1e-12,gtol=1e-8))
    ensure(fit.success and np.isfinite(fit.x).all() and max(abs(fit.jac))<1e-3,"Unstable fit")
    return dict(mean=mean.tolist(), std=std.tolist(), coef=fit.x.tolist(), loss=float(fit.fun))


def margins(model, x):
    return model["coef"][0]+((x-model["mean"])/model["std"])@model["coef"][1:]


def auc_samples(y, scores, link, draws, equal_parent=False):
    """Sum pairwise U over all text pairs, with a multiplicity per selected source."""
    h, g = y==0, y==1
    n = draws.shape[1]
    a, b = np.bincount(link[h],minlength=n), np.bincount(link[g],minlength=n)
    comp = scores[g,None]-scores[None,h]
    u = (comp>0).astype(float) + 0.5*(comp==0)
    acc = np.zeros((n,n))
    np.add.at(acc, (link[g,None], link[None,h]), u)
    if equal_parent:
        acc /= np.maximum(1,b[:,None]*a[None,:])
        a,b = a>0, b>0
    w = np.vstack((np.ones(n), draws))
    denom = (w@a)*(w@b)
    ensure(np.all(denom>0), "No support")
    auc = np.sum((w@acc)*w,axis=1)/denom
    if not equal_parent:
        positive = rankdata(scores)[g]
        literal = (positive.sum()-len(positive)*(len(positive)+1)/2)/(h.sum()*g.sum())
        ensure(math.isclose(float(auc[0]),literal, abs_tol=1e-12), "AUROC arithmetic")
    return auc


def design(rows, fields):
    x = np.array([[r["cues"][k] for k in fields] for r in rows], dtype=float)
    y = np.array([ORIGINS.index(r["origin"]) for r in rows])
    return x,y


def score(train, targets, parents, include_singles=True):
    counts = draws_for(parents,REPS,BOOTSTRAP_SEED)
    by_id = {p["source_id"]:i for i,p in enumerate(parents)}
    outputs = {}
    groups = dict(GROUPS, all=sum(GROUPS.values(),()))
    for name, fields in groups.items():
        x,y = design(train, fields)
        model = logistic(x,y,1/np.bincount(y)[y])
        results, distributions, singles = {}, {}, {}
        for run, rows in targets.items():
            tx, ty = design(rows, fields)
            ix = np.array([by_id[r["pair_id"]] for r in rows])
            pred = margins(model, tx)
            dist = auc_samples(ty,pred,ix,counts)
            distributions[run] = dist
            alternate = auc_samples(ty,pred,ix,counts, True)
            results[run] = dict(n=np.bincount(ty).tolist(), auc=float(dist[0]), bands=bands(dist[1:]),
                                equal_parent=float(alternate[0]), parent_bands=bands(alternate[1:]),
                                scores=pred.tolist())
            if name=="all" or not include_singles:
                continue
            for j,k in enumerate(fields):
                # Retain direction as observed in train, even if it is reversed in test.
                slope = np.sign(x[y==1,j].mean()-x[y==0,j].mean())
                v = tx[:,j]
                raw = auc_samples(ty,v,ix,counts)
                linear = raw if slope>0 else 1-raw if slope<0 else np.full_like(raw,0.5)
                sides = [[float(v[ty==a].mean()), float(np.median(v[ty==a]))] for a in range(2)]
                singles.setdefault(k,{})[run] = dict(direction=int(slope), means_medians=sides,
                    g_above=float(raw[0]), auc=float(linear[0]), bands=bands(linear[1:]))
        control = next(iter(distributions.values()))
        for run,dist in distributions.items():
            gap = dist-control
            results[run].update(change=float(gap[0]), change_bands=bands(gap[1:]))
        outputs[name] = dict(features=list(fields), fit=model, outcomes=results, singles=singles)
    return outputs


def clean_split(train, test):
    for k in ("source_id","duplicate_group","sha256"):
        ensure(not {p[k] for p in train}.intersection(p[k] for p in test), "Overlap by "+k)


def run(root, study, names, fmt):
    dest = root/"assessment/cue-transfer-v1"/identifier(study)/fmt
    train, dev, train_stamps = panel(root, DEV, fmt)
    test, arms, stamps = panel(root, names, fmt)
    clean_split(train, test)
    train_hash = {r["text_sha256"] for rows in dev.values() for r in rows}
    ensure(not train_hash.intersection(r["text_sha256"] for rows in arms.values() for r in rows),
           "Identical text in train and test")
    config = dict(study=study, names=list(names), fmt=fmt, seed=BOOTSTRAP_SEED, draws=REPS,
                  train=train, test=test, dev_stamps=train_stamps, stamps=stamps, code=filehash(Path(__file__)))
    seal(dest/"plan.json",config)
    seal(dest/"features.json", dict(dev=dev, test=arms))
    report = dict(plan=filehash(dest/"plan.json"), data=filehash(dest/"features.json"), comparisons={})
    for lang in ("ru","en"):
        select = lambda rows:[r for r in rows if r["lang"]==lang]
        view = {r:select(rows) for r,rows in arms.items()}
        for name, training in dev.items():
            result = score(select(training),view,select(test),include_singles=(name==PILOT))
            report["comparisons"].setdefault(lang,{})[name] = result
            print(fmt,lang,name,"pairs",len(select(train)),len(select(test)), flush=True)
            print("groups", *result, flush=True)
            for k in names:
                print(k, *[round(r["outcomes"][k]["auc"],4) for r in result.values()],flush=True)
    seal(dest/"report.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("study")
    parser.add_argument("names",nargs="*",default=list(TEST))
    parser.add_argument("--formats",nargs="+",choices=("whole","segments"),default=["whole","segments"])
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    os.umask(0o077)
    ensure(len(args.names)==len(set(args.names))>=2, "Distinct test conditions required")
    with lock(base/"assessment/cue-transfer-v1"/identifier(args.study)/".lock"):
        for fmt in args.formats:
            run(base, args.study, args.names, fmt)
