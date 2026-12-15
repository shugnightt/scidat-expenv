"""Train the measured detectors with a fixed, label-free dash mapping in both classes."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

from pipeline.io import filehash, hexdigest, lock, read
from .cross_source import ID as JOIN
from .detector_assets import verified
from .detector_kernel import fit_detector, macro_threshold
from .detector_transfer import WIDTH, predictor, ready, remove_io, tokenize
from .measured_panel import NAME, panel
from .paired_outcomes import check_logits, frozen, identity
from .paired_panel import ARMS, ensure
from .replication import seal
from .typography_effect import DASH, normalize

STUDY = "dash-fit-314-v1"
SEEDS = (20261212087, 20261212088)
FILES = ("plan.json", "best-state.pt", "learning-curve.json", "validation.json")


def mapped(rows):
    out = []
    for row in rows:
        ensure(row["sha"] == hexdigest(row["text"].encode()), "Original SHA changed")
        text = normalize(row["text"],"dash")
        ensure(normalize(text,"dash") == text and len(text) == len(row["text"]) and
               text == row["text"].replace("\u2013","-").replace("\u2014","-"), "Different rule")
        vals = {k:v for k,v in row.items() if k not in ("length","tokens")}
        out.append(dict(vals,text=text,input_sha=hexdigest(text.encode())))
    ensure(identity(out) == identity(rows), "Changed order or class")
    return out


def options(settings, path):
    ensure(settings == dict(model=settings["model"], epochs=5, lr=5e-5, batch=4, warmup_steps=50,
           weight_decay=.01, accumulation=1, fp32=True, width=WIDTH, updates=640, eval_batch=12,
           criterion="first highest validation AUROC on prefix", primary_cut=0,
           inference="length-weighted logit difference over every non-overlapping block"),
           "Training protocol changed")
    return SimpleNamespace(model=path,batch=4,accumulation=1,eval_batch=12,epochs=5,fp32=True,
                           warmup_steps=50,learning_rate=5e-5)


def verify_links(root):
    src = root/"assessment"/JOIN/"report.json"
    d = read(src)
    ensure(not d["edges"] and d["split"] == filehash(root/NAME/"split.json") and
           d["code"] == filehash(Path(__file__).with_name("cross_source.py")) and
           len(d["cases"]) == 1628 + 13000 and d["probes"] == math.comb(1628,2)+1628*13000,
           "Review cross-source matches or changed index before running")
    return filehash(src)


def check_run(folder):
    receipt = read(folder/"fit.json")
    plan = read(folder/"plan.json")
    ensure(receipt["files"] == {f:filehash(folder/f) for f in FILES} and
           receipt["trial"]==folder.name==plan["trial"], "Receipt mismatch")
    curve = read(folder/"learning-curve.json")
    val = read(folder/"validation.json")
    ensure([x["successful_updates"] for x in curve] == [128*i for i in range(1,6)] and
           [x["epoch"] for x in curve] == list(range(1,6)) and
           max(curve,key=lambda x:x["validation_auc_first"]) == receipt["best"] and
           val["records"] == plan["validation"], "Checkpoint selection mismatch")
    import numpy as np
    y = np.array([r["label"] for r in val["records"]])
    for info in val["predictions"].values():
        check_logits(info,y,receipt["cut"])
    from sklearn.metrics import roc_auc_score
    prefix = np.array(val["selection"])
    repeated = np.array(val["predictions"]["first"]["scores"])
    ensure(np.max(abs(prefix-repeated)) < 5e-4 and np.array_equal(prefix>=0,repeated>=0)
           and abs(receipt["best"]["validation_auc_first"]-roc_auc_score(y,prefix))<1e-12
           and receipt["cut"] == macro_threshold(y,prefix), "Validation replay")
    return plan, receipt


def prepare(root, arm, seed, samples, cfg, tok, spec):
    ensure(cfg["seeds"]==list(SEEDS) and seed in SEEDS, "Seeds changed")
    folder0, base, audit = frozen(root,arm,seed,True)
    cert = read(root/NAME/"outcomes-final.json")
    ensure(base["settings"]["model"]==spec and audit["receipts"]==cert["fits"][folder0.name]["receipts"]
           and cert["split"]==filehash(root/NAME/"split.json"), "Control model changed")
    mapped_data = {}
    folder = root/STUDY/folder0.name
    plan = dict(trial=folder.name,arm=arm,seed=seed,control=filehash(folder0/"plan.json"),
                receipts=audit["receipts"],settings=base["settings"],join=verify_links(root),
                method=DASH, code=filehash(Path(__file__)), mapping=filehash(Path(__file__).with_name("typography_effect.py")))
    for role, size in (("train",510),("validation",60)):
        rows = samples[arm][role]
        tokenize(tok,rows)
        ensure(base[role]==remove_io(rows) and len(rows)==size, "Different raw split")
        new = mapped(rows)
        tokenize(tok,new)
        plan[role] = remove_io(new)
        mapped_data[role] = new
        for label in (0,1):
            pairs = [(r,n) for r,n in zip(rows,new,strict=True) if r["label"]==label]
            changes = Counter((r["text"]!=n["text"], r["tokens"]!=n["tokens"],
                               r["tokens"][:WIDTH]!=n["tokens"][:WIDTH]) for r,n in pairs)
            print(folder.name,role,label,"changes: text/full tokens/prefix",dict(changes),flush=True)
    ensure(len({r["input_sha"] for rows in mapped_data.values() for r in rows})==570,
           "Collision in mapped train and validation")
    seal(folder/"plan.json",plan)
    return folder, plan, mapped_data


def fit(root, arm, seed, check_only):
    import torch
    import transformers
    torch.set_num_threads(1)
    path, spec = verified(root)
    tok = ready(torch, transformers, path)
    samples, cfg = panel(root)
    folder,plan,data = prepare(root,arm,seed,samples,cfg,tok,spec)
    args = options(plan["settings"],path)
    if (folder/"fit.json").is_file():
        check_run(folder)
        return
    if check_only:
        return
    ensure(not any((folder/f).exists() for f in (*FILES[1:],"best-state.tmp")),
           "Keep incomplete attempt for inspection")
    ensure(shutil.disk_usage(root).free > (60 << 30) and torch.cuda.is_available()
           and torch.cuda.mem_get_info()[0] > (12 << 30), "Device or disk capacity")
    job = dict(id=folder.name,seed=seed,fit=data["train"],validation=data["validation"])
    model, curve, best, weights = fit_detector(torch,transformers,tok,args,job,folder,WIDTH,"cuda")
    ensure(curve == read(folder/"learning-curve.json") and weights==filehash(folder/"best-state.pt"),
           "Changed weights or curve")
    val = data["validation"]
    from .detector_kernel import evaluate
    logits, _ = evaluate(torch,model,tok,val,WIDTH,12,"cuda",False,False)
    cut = macro_threshold([r["label"] for r in val],logits)
    outcome = predictor(torch,model,tok,val,cut,"cuda")
    outcome["selection"] = logits.tolist()
    seal(folder/"validation.json",outcome)
    seal(folder/"fit.json",dict(trial=folder.name,best=best,cut=float(cut),
                                files={f:filehash(folder/f) for f in FILES}))
    check_run(folder)
    print("verified",folder.name,best["epoch"],best["validation_auc_first"],cut,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("arm",choices=tuple(ARMS))
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"checks/detector-transfer.lock"):
        fit(root,args.arm,args.seed,args.check)
