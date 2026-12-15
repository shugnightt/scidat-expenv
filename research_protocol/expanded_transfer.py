"""Expand the certified paired protocol to both production families and the fixed mixed corpus."""
import argparse
from collections import Counter
import math
import os
import time
from pathlib import Path
import shutil
from types import SimpleNamespace

from pipeline.io import filehash, lock, read, save
from .compare_registry import TRACKS
from .detector_assets import verified
from .detector_kernel import fit_detector, evaluate, macro_threshold
from .detector_transfer import WIDTH, predictor, ready, remove_io, tokenize
from .paired_panel import PRIMARY, ensure, external
from .expanded_panel import NAME, ARMS, panel
from .paired_transfer import checked
from .replication import seal

INTERNAL = tuple("internal-" + arm for arm in ARMS)
EXTRA = tuple(k for k in TRACKS if k not in PRIMARY)
CHECKS = ("validation", *INTERNAL, *PRIMARY)


def training_plan(root, arm, seed, inputs, registration, tokenizer, spec):
    samples = inputs[arm]
    train, val = samples["train"], samples["validation"]
    tests = {"internal-"+name:pair["internal_test"] for name,pair in inputs.items()}
    ensure(seed in registration["seeds"], "Unregistered initialization")
    ensure(not set(r["group"] for r in train).intersection(
        r["group"] for rows in (val, *tests.values()) for r in rows), "Parent leakage")
    for group in (train, val, *tests.values()):
        tokenize(tokenizer, group)
        counts = Counter((r["source_id"], r["label"]) for r in group)
        ensure(counts and all(n == 1 and counts[sid,1-side] == 1 for (sid,side),n in counts.items()),
               "Missing or duplicated member of a pair")
    updates = math.ceil(len(train)/4) * 5
    folder = root/NAME/(arm+"-"+str(seed))
    config = dict(model=spec, epochs=5, lr=5e-5, batch=4, warmup_steps=50, weight_decay=.01,
                  accumulation=1, fp32=True, width=WIDTH, updates=updates, eval_batch=12,
                  criterion="first highest validation AUROC on prefix", primary_cut=0,
                  inference="length-weighted logit difference over every non-overlapping block")
    code = {name:filehash(Path(__file__).with_name(name+".py"))
            for name in ("detector_kernel","detector_transfer","paired_panel","paired_transfer",
                         "measured_panel","shift_context","expanded_panel","expanded_transfer")}
    intent = dict(arm=arm, seed=seed, settings=config, implementation=code,
                  registration=filehash(root/NAME/"split.json"), train=remove_io(train),
                  validation=remove_io(val),internal={k:remove_io(v) for k,v in tests.items()})
    seal(folder/"plan.json", intent)
    print("plan",arm,seed,"updates",updates,"examples",len(train),len(val),
          {k:len(v) for k,v in tests.items()},"above 510 train",sum(r["length"]>WIDTH for r in train),flush=True)
    return folder, intent, train, val, tests


def expected(extra):
    if extra:
        return ["fit.json",*[k+".json" for k in EXTRA]]
    return ["plan.json","learning-curve.json","best-state.pt",*[k+".json" for k in CHECKS]]


def run_trial(root, arm, seed, mode):
    import torch
    import transformers
    torch.set_num_threads(1)
    model_path, spec = verified(root)
    tok = ready(torch, transformers, model_path)
    inputs, registration = panel(root)
    folder, plan, train, val, tests = training_plan(root, arm, seed, inputs, registration, tok, spec)
    if mode == "check":
        return
    extra = mode == "extra"
    receipt = "extra.json" if extra else "fit.json"
    if (folder/receipt).is_file():
        checked(folder,receipt,expected(extra))
        return
    ensure(shutil.disk_usage(root).free > (60 << 30), "Disk reserve")
    ensure(not any((folder/f).exists() for f in expected(extra) if f not in ("plan.json","fit.json")),
           "Inspect partial fit or evaluation before attempting recovery")
    ensure(torch.cuda.is_available(),"Missing GPU")
    for step in range(360):
        if torch.cuda.mem_get_info()[0] > ((8 if extra else 18) << 30):
            break
        if step%20==0:
            print("waiting for accelerator capacity",step,flush=True)
        time.sleep(30)
    else:
        raise RuntimeError("Insufficient GPU memory after bounded wait")
    trial = folder.name
    if extra:
        done = checked(folder, "fit.json", expected(False))
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            str(model_path), num_labels=2, local_files_only=True)
        model.load_state_dict(torch.load(folder/"best-state.pt", map_location="cpu", weights_only=True))
        model.to("cuda").eval()
        cut, best = done["cut"], done["best"]
        keys = EXTRA
    else:
        args = SimpleNamespace(model=model_path,batch=4,accumulation=1,eval_batch=12,epochs=5,fp32=True,
                               warmup_steps=50, learning_rate=5e-5)
        job = dict(id=trial, seed=seed, fit=train, validation=val)
        model, curve, best, weights = fit_detector(torch, transformers, tok, args, job, folder, WIDTH, "cuda")
        ensure(curve[-1]["successful_updates"] == plan["settings"]["updates"] and
               weights == filehash(folder/"best-state.pt") and
               max(curve,key=lambda x:x["validation_auc_first"]) == best, "Fit verification")
        logits, _ = evaluate(torch,model,tok,val,WIDTH,12,"cuda",False,False)
        cut = macro_threshold([r["label"] for r in val],logits)
        tests["validation"] = val
        keys = CHECKS
    before = {name:filehash(folder/name) for name in expected(extra) if name not in {k+".json" for k in keys}}
    for key in keys:
        if key in tests:
            test = tests[key]
        else:
            test = external(root,key,registration["external"][key])
            tokenize(tok,test)
        summary = predictor(torch, model, tok, test, cut, "cuda")
        summary.update(tokens=sum(r["length"] for r in test),
                       windows=sum(math.ceil(r["length"]/WIDTH) for r in test),
                       labels=dict(Counter(str(r["label"]) for r in test)))
        save(folder/(key+".json"),summary)
        before[key+".json"] = filehash(folder/(key+".json"))
        scores = summary["predictions"]["whole"]
        print("score",trial,key,best["epoch"],round(scores["auroc"],6),round(scores["macro_f1"],6),
              scores["tn_fp_fn_tp"],summary["windows"],flush=True)
    ensure(set(before) == set(expected(extra)) and all(filehash(folder/k)==sha for k,sha in before.items()),
           "Changed model or results")
    save(folder/receipt,dict(trial=trial,files=before,best=best,cut=float(cut)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("check","fit","extra"))
    parser.add_argument("arm",choices=tuple(ARMS))
    parser.add_argument("seed",type=int)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"checks/detector-transfer.lock"):
        run_trial(root,args.arm,args.seed,args.mode)


if __name__ == "__main__":
    main()
