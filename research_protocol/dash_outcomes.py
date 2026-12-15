"""Evaluate the registered normalization contrast, paired by document and initialization."""
import argparse
import gc
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.io import canonical, filehash, hexdigest, lock, read
from .cutpoints import lineage, metrics
from .dash_fit import STUDY, SEEDS, check_run, mapped, verify_links
from .detector_assets import verified
from .detector_transfer import WIDTH, predictor, ready, remove_io, tokenize
from .measured_panel import NAME, panel
from .paired_outcomes import base_schedule, check_logits, frozen, identity
from .paired_panel import ARMS, PRIMARY, ensure, external
from .paired_transfer import EXTRA, INTERNAL
from .replication import seal
from .transfer_stats import measure, schedule, describe
from .typography_effect import ID as ORIGINAL, TOL

PANEL = (*INTERNAL,*PRIMARY)
ID = "dash-test-314-v1"


def check_inputs(root):
    directory = root/STUDY
    baseline, seeds = lineage(root)
    ensure(list(SEEDS)==seeds, "Initializations")
    td = root/NAME/ORIGINAL
    sources = read(td/"receipt.json")
    ensure(sources["design"] == filehash(td/"design.json") and
           all(filehash(td/name)==sha for name,sha in sources["files"].items()),"Reference mismatch")
    join = verify_links(root)
    evidence = dict(original=filehash(root/NAME/"outcomes-final.json"),
                    mapped=filehash(td/"receipt.json"),fits={},join=join,
                    code=filehash(Path(__file__)))
    for arm in ARMS:
        for seed in SEEDS:
            base, old, chk = frozen(root,arm,seed,True)
            new = directory/base.name
            plan, fit = check_run(new)
            ensure(plan["seed"]==seed and plan["arm"]==arm and plan["settings"]==old["settings"]
                   and plan["join"]==join and plan["control"]==filehash(base/"plan.json")
                   and plan["receipts"]==chk["receipts"]==baseline["fits"][base.name]["receipts"]
                   and plan["code"]==filehash(Path(__file__).with_name("dash_fit.py"))
                   and plan["mapping"]==filehash(Path(__file__).with_name("typography_effect.py"))
                   and all(identity(plan[k])==identity(old[k]) for k in ("train","validation")),
                   "Different fit")
            evidence["fits"][base.name] = filehash(new/"fit.json")
    return baseline, evidence


def predict(root, dest, tracks, evidence):
    import torch
    import transformers
    torch.set_num_threads(1)
    path, spec = verified(root)
    tok = ready(torch,transformers,path)
    samples, cfg = panel(root)
    ensure(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>5*(1<<30),"GPU capacity")
    output = dict(sources=evidence, scores={})
    for arm in ARMS:
        for seed in SEEDS:
            name = arm+"-"+str(seed)
            new = root/STUDY/name
            plan, fit = check_run(new)
            ensure(spec==plan["settings"]["model"], "Architecture or weights")
            for part in ("train","validation"):
                data = mapped(samples[arm][part])
                tokenize(tok,data)
                ensure(remove_io(data)==plan[part], "Input replay")
                if part == "validation":
                    validation = data
            known = {r[k] for part in ("train","validation") for r in plan[part] for k in ("sha","input_sha")}
            model = transformers.AutoModelForSequenceClassification.from_pretrained(
                str(path),num_labels=2,local_files_only=True)
            model.load_state_dict(torch.load(new/"best-state.pt",map_location="cpu",weights_only=True))
            model.to("cuda").eval()
            val = predictor(torch,model,tok,validation,fit["cut"],"cuda")
            saved = read(new/"validation.json")
            for mode in ("first","whole"):
                a = np.array(val["predictions"][mode]["scores"])
                b = np.array(saved["predictions"][mode]["scores"])
                ensure(np.max(abs(a-b))<TOL and np.array_equal(a>=0,b>=0), "Validation replay")
            for key in tracks:
                result = dest/name/(key+".json")
                orig = root/NAME/name/(key+".json")
                raw = read(orig)
                src = dict(inputs=hexdigest(canonical(evidence)),original=filehash(orig),
                           checkpoint=fit["files"]["best-state.pt"])
                if not result.exists():
                    rows = (samples[key.split("-")[1]]["internal_test"] if key in INTERNAL else
                            external(root,key,cfg["external"][key]))
                    tokenize(tok,rows)
                    ensure(remove_io(rows)==raw["records"],"Different test records")
                    variant = mapped(rows)
                    tokenize(tok,variant)
                    ensure(not any(r[k] in known for r in variant for k in ("sha","input_sha")),
                           "Derived training/test collision")
                    predictions = {}
                    for code,test in (("11",variant),("10",rows)) if key in PANEL else (("11",variant),):
                        p = predictor(torch,model,tok,test,fit["cut"],"cuda")
                        predictions[code] = p
                    seal(result,dict(source=src, predictions=predictions))
                done = read(result)
                ensure(done["source"]==src, "Stale predictions")
                output["scores"][name+"/"+key+".json"] = filehash(result)
                print("verified", name,key,len(raw["records"]), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    seal(dest/"receipt.json",output)


def check_point(y, s, w, info=None):
    out = measure(y,s,w)
    errors, cm = metrics(y,s,0,w)
    ensure(np.allclose(errors["macro_f1"],out["macro_f1"],rtol=0,atol=1e-12),"Macro F1")
    out.update(errors)
    pos,neg = s[y==1],s[y==0]
    direct = ((pos[:,None]>neg).mean() + .5*(pos[:,None]==neg).mean())
    ensure(abs(direct-out["auroc"][0])<1e-12 and
           abs(roc_auc_score(y,s)-direct)<1e-12, "Pair counting")
    if info is not None:
        ensure(info["tn_fp_fn_tp"]==cm and
               all(abs(out[k][0]-info[k])<1e-12 for k in ("auroc","macro_f1")), "Predictor discrepancy")
    return out


def cells(root,dest,key,arm,seed,records,y,w):
    name = arm+"-"+str(seed)
    raw = root/NAME/name/(key+".json")
    orig = read(raw)
    new = read(dest/name/(key+".json"))
    ensure(new["source"]["original"]==filehash(raw) and orig["records"]==records,
           "Evaluation order")
    scores, results = {},{}
    for code, entry in {"00":orig, **new["predictions"]}.items():
        ensure(identity(entry["records"])==identity(records), "Different sample")
        data = entry["predictions"]["whole"]
        fit = read(root/(NAME if code=="00" else STUDY)/name/"fit.json")
        scores[code] = check_logits(data,y,fit["cut"])
        results[code] = check_point(y,scores[code],w,data)
    if key in PANEL:
        replay = read(root/NAME/ORIGINAL/name/(key+".json"))
        condition = replay["variants"]["dash"]
        ensure(replay["source_file"]==filehash(raw) and
               replay["source"]==hexdigest(canonical(records)) and
               np.max(abs(np.array(replay["baseline"])-scores["00"]))<TOL, "Original cell changed")
        transformed = new["predictions"]["11"]["records"]
        ensure([j for j,d in enumerate(transformed) if d["input_sha"]!=d["sha"]] ==
               condition["chars_changed"] and
               [transformed[i]["input_sha"] for i in condition["tokens_changed"]]==condition["text_sha"],
               "Inconsistent transformations")
        scores["01"] = np.asarray(condition["scores"])
        results["01"] = check_point(y,scores["01"],w)
        for a,b in (("01","00"),("11","10")):
            results[a]["flips"] = w@((scores[a]>=0)!=(scores[b]>=0)).astype(float)/w.sum(axis=1)
    return results


def details(values, adjusted=False):
    ensure(values.shape[0] == 2 and np.isfinite(values).all(), "Both seeds required")
    x = values.mean(axis=0)
    d = dict(mean=describe(x),seeds=values[:,0].tolist())
    if adjusted:
        d["bonferroni_8"] = np.quantile(x[1:],[.003125,.996875]).tolist()
    return d


def compare(estimates, strict):
    entries = {code:{k:np.stack([item[code][k] for item in estimates]) for k in group}
               for code,group in estimates[0].items()}
    report = {code:{k:details(x) for k,x in items.items()} for code,items in entries.items()}
    for a,b in (("11","00"),("11","01"),("10","00"),("01","00"),("11","10")):
        if a not in entries or b not in entries:
            continue
        change = {}
        for k, x in entries[a].items():
            if k in entries[b]:
                change[k] = details(x-entries[b][k], strict and a+b=="1100" and k in ("auroc","macro_f1"))
        report[a+"-"+b] = change
    if "10" in entries:
        report["interaction"] = {k:details(entries["11"][k]-entries["10"][k]
                                            -entries["01"][k]+entries["00"][k])
                                 for k in entries["00"]}
    return report


def report(root,dest,tracks,baseline,evidence):
    source = read(dest/"receipt.json")
    wanted = {name+"/"+k+".json" for name in evidence["fits"] for k in tracks}
    ensure(source["sources"]==evidence and wanted==set(source["scores"]) and
           all(filehash(dest/k)==s for k,s in source["scores"].items()),"Receipt mismatch")
    out = dict(receipt=filehash(dest/"receipt.json"), tracks={})
    for key in tracks:
        records = read(root/NAME/("v2-"+str(SEEDS[0]))/(key+".json"))["records"]
        y = np.array([r["label"] for r in records],dtype=np.int32)
        w,spec = base_schedule(records,y) if key in INTERNAL else schedule(records,y,key)
        ensure(spec == baseline["tracks"][key]["schedule"] and
               baseline["tracks"][key]["test"] == hexdigest(canonical(identity(records))), "Draws or sample")
        result = out["tracks"][key] = {}
        for arm in ARMS:
            estimates = [cells(root,dest,key,arm,s,records,y,w) for s in SEEDS]
            changes = compare(estimates,key in PRIMARY)
            result[arm] = changes
            s = changes["11-00"]
            print(key,arm,"AUROC,F1,FPR,FNR",*[round(s[k]["mean"]["point"],5) for k in
                  ("auroc","macro_f1","fpr","fnr")],flush=True)
    seal(dest/"summary.json",out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("part",choices=("paired","extra"))
    parser.add_argument("--report-only",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    dest = root/STUDY/ID/args.part
    tracks = PANEL if args.part=="paired" else EXTRA
    os.umask(0o077)
    with lock(root/"checks/detector-transfer.lock"):
        base,evidence = check_inputs(root)
        if not args.report_only:
            predict(root,dest,tracks,evidence)
        report(root,dest,tracks,base,evidence)


if __name__ == "__main__":
    main()
