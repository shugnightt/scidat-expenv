"""Audit validation cutpoints without changing the registered zero operating point."""
import argparse
from fractions import Fraction
import math
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from pipeline.io import canonical, filehash, hexdigest, lock, read
from .compare_registry import TRACKS
from .measured_panel import NAME
from .paired_outcomes import check_logits, frozen, identity, base_schedule
from .paired_panel import ARMS, PRIMARY, ensure
from .paired_transfer import INTERNAL
from .replication import seal
from .transfer_stats import schedule
from .uncertainty import bands

CUTS = ("zero","archived_first","validation_whole")
METRICS = ("macro_f1","fpr","fnr")
STUDY = "cutpoint-audit-314-v1"


def exact_cut(y, scores):
    """Enumerate all distinct threshold partitions using exact rational Macro-F1 ties."""
    ensure(set(y) == {0,1} and np.isfinite(scores).all() and len(scores)==len(y), "Invalid validation")
    cuts = sorted({0., *map(float,scores), math.nextafter(float(max(scores)), math.inf)})
    choices = []
    for cut in cuts:
        positives = scores>=cut
        tp = int(sum(int(a) for a,b in zip(y,positives,strict=True) if b))
        tn = int(sum(int(1-a) for a,b in zip(y,positives,strict=True) if not b))
        errors = len(y)-tp-tn
        value = Fraction(tp,2*tp+errors)+Fraction(tn,2*tn+errors)
        score = f1_score(y, positives, average="macro")
        ensure(math.isclose(float(value),score,abs_tol=1e-14), "Macro-F1 arithmetic")
        choices.append((value,-abs(cut),-cut))
    best = max(choices)
    return dict(cut=-best[2], f1=float(best[0]), choices=len(choices),
                ties=sum(c[0]==best[0] for c in choices))


def metrics(y, scores, threshold, weights):
    """Class-conditional errors and class-symmetric F1 at a fixed logit cut."""
    pred = scores>=threshold
    values = np.column_stack([weights[:,(y==i)&(pred==j)].sum(axis=1)
                              for i in (0,1) for j in (0,1)])
    tn,fp,fn,tp = values.T.astype(float)
    a = tp/(2*tp+fn+fp) + tn/(2*tn+fn+fp)
    ensure(math.isclose(a[0], f1_score(y,pred,average="macro"),abs_tol=1e-14), "Confusion arithmetic")
    return dict(macro_f1=a, fpr=fp/(tn+fp), fnr=fn/(tp+fn)), values[0].tolist()


def lineage(root):
    folder = root/NAME
    result = read(folder/"outcomes-final.json")
    splits = read(folder/"split.json")
    ensure(result["mode"]=="final" and result["archive_check"]==filehash(folder/"archive-check.json")
           and result["split"]==filehash(folder/"split.json") and splits["seeds"]==result["seeds"],
           "Need final checked predictions")
    return result, splits["seeds"]


def validation(folder, plan, stamp):
    detail = read(folder/"validation.json")
    rows = detail["records"]
    ensure(rows==plan["validation"] and len(rows)==60 and len({r["group"] for r in rows})==30
           and not {r["group"] for r in rows}.intersection(t["group"] for t in plan["train"]),
           "Validation mismatch")
    y = np.array([r["label"] for r in rows])
    old = stamp["cut"]
    checks = {}
    for fmt in ("first","whole"):
        info = detail["predictions"][fmt]
        x = check_logits(info,y,old)
        obs = exact_cut(y,x)
        legacy = f1_score(y,x>=old,average="macro")
        ensure(math.isclose(legacy,info["macro_f1_at_validation_cut"],abs_tol=1e-14)
               and math.isclose(roc_auc_score(y,x),info["auroc"],abs_tol=1e-14),
               "Incorrect saved validation score")
        checks[fmt] = dict(obs, archived_f1=float(legacy), auroc=info["auroc"],
                           disagreement=int(np.count_nonzero((x>=old)!=(x>=obs["cut"]))))
    cuts = dict(zero=0., archived_first=old, validation_whole=checks["whole"]["cut"])
    return dict(cuts=cuts, checks=checks, source=filehash(folder/"validation.json"),
                checkpoint=stamp, validation_auroc=stamp["best"]["validation_auc_first"])


def test_track(track, fits, seeds, plan, previous):
    rows = None
    fitscores, cm, order = {},{},{}
    for (arm,seed), folder in fits.items():
        doc = read(folder/(track+".json"))
        if rows is None:
            rows = doc["records"]
            y = np.array([r["label"] for r in rows], dtype=np.int32)
            weights,spec = (base_schedule(rows,y) if track in INTERNAL else
                            schedule(rows,y,track) if track in PRIMARY else
                            (np.ones((1,len(y)),dtype=np.int16), None))
            ensure(hexdigest(canonical(identity(rows)))==previous["test"]
                   and (spec is None or spec==previous["schedule"]), "Wrong predictions or draws")
        ensure(rows==doc["records"], "Inconsistent record order")
        cuts = plan["fits"][folder.name]["cuts"]
        info = doc["predictions"]["whole"]
        x = check_logits(info,y,cuts["archived_first"])
        ensure(math.isclose(roc_auc_score(y,x),info["auroc"],abs_tol=1e-12), "Ranking changed")
        order[folder.name] = info["auroc"]
        cm[folder.name] = {}
        for k in CUTS:
            measures, table = metrics(y,x,cuts[k],weights)
            cm[folder.name][k] = table
            if k in ("zero","archived_first"):
                field = "macro_f1" if k=="zero" else "macro_f1_at_validation_cut"
                ensure(math.isclose(measures["macro_f1"][0],info[field],abs_tol=1e-12), "Score drift")
            fitscores[arm,seed,k] = measures
    table = {}
    for col in METRICS:
        values = {a:{c:np.stack([fitscores[a,s,c][col] for s in seeds]) for c in CUTS} for a in ARMS}
        values["difference"] = {c:values["v38"][c]-values["v2"][c] for c in CUTS}
        def summary(x):
            z = x.mean(axis=0)
            return dict(point=float(z[0]), seeds=x[:,0].tolist(), bands=bands(z[1:]) if len(z)>1 else None)
        table[col] = {a:{c:summary(v) for c,v in {**d,"whole_minus_zero":d["validation_whole"]-d["zero"],
                     "whole_minus_first":d["validation_whole"]-d["archived_first"]}.items()}
                      for a,d in values.items()}
    return dict(test=previous["test"], paired_draws=spec, auroc=order, confusion=cm, metrics=table)


def audit(root, dest):
    previous,seeds = lineage(root)
    plan = dict(code=filehash(Path(__file__)), previous=filehash(root/NAME/"outcomes-final.json"),
                seeds=seeds, fits={})
    fits = {}
    for arm in ARMS:
        for seed in seeds:
            folder, args, stamp = frozen(root,arm,seed,True)
            ensure(stamp["receipts"]==previous["fits"][folder.name]["receipts"], "Wrong fit")
            fits[arm,seed] = folder
            info = validation(folder,args,stamp)
            plan["fits"][folder.name] = info
            print(folder.name,"cuts",info["cuts"],"discrepant prefix decisions",
                  info["checks"]["first"]["disagreement"], flush=True)
    seal(dest/"validation-only.json",plan)
    report = dict(validation=filehash(dest/"validation-only.json"), tracks={})
    for track in (*INTERNAL,*TRACKS):
        row = test_track(track,fits,seeds,plan,previous["tracks"][track])
        report["tracks"][track] = row
        print(track, "macro at 0, prefix, whole", *(np.round([row["metrics"]["macro_f1"][arm][k]["point"]
              for k in CUTS],4).tolist() for arm in ARMS), flush=True)
    seal(dest/"final.json", report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root = parser.parse_args().root.resolve(strict=True)
    os.umask(0o077)
    dest = root/NAME/STUDY
    with lock(dest/".lock"):
        audit(root,dest)
