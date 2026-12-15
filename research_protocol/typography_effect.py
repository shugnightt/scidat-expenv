"""Paired typography interventions at fixed detector weights, no editing of source artifacts."""
import argparse
import gc
import math
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.io import canonical, filehash, hexdigest, lock, read
from .cutpoints import lineage, metrics
from .detector_assets import verified
from .detector_kernel import evaluate, logits_pass, macro_threshold
from .detector_transfer import WIDTH, ready, remove_io, tokenize
from .measured_panel import NAME, panel
from .paired_outcomes import base_schedule, frozen, identity
from .paired_panel import ARMS, PRIMARY, ensure, external
from .paired_transfer import INTERNAL
from .replication import seal
from .transfer_stats import measure, schedule, describe

ID = "typography-314-v1"
TRACKS = (*INTERNAL,*PRIMARY)
DASH = {"—":"-", "–":"-"}
MAPS = {"dash":DASH, "combined":{**DASH, **dict.fromkeys('“”„«»','"'),
                                  **dict.fromkeys("\u00a0\u2009\u202f"," ")}}
TOL = 5e-4


def normalize(text, variant):
    return text.translate(str.maketrans(MAPS[variant]))


def independent_pool(logits, owners, weights, lengths):
    """Use ordered slices and exact summation instead of bincount for a replay audit."""
    prefix, result = [], []
    offset = 0
    ensure(len(logits)==len(owners)==len(weights) and np.isfinite(logits).all(), "Shape")
    for j,n in enumerate(lengths):
        expected = [min(WIDTH,n-i) for i in range(0,n,WIDTH)]
        end = offset+len(expected)
        ensure(n>0 and list(weights[offset:end])==expected and list(owners[offset:end])==[j]*len(expected),
               "Chunk omission or ownership mismatch")
        prefix.append(logits[offset])
        result.append(math.fsum(float(x)*int(w) for x,w in zip(logits[offset:end],expected,strict=True))/n)
        offset=end
    ensure(offset==len(logits), "Unexpected chunks")
    return np.array(prefix),np.array(result)


def alternatives(tokenizer, original):
    plans = {}
    for mode in MAPS:
        rows, indices = [], []
        for i,row in enumerate(original):
            text = normalize(row["text"], mode)
            if text!=row["text"]:
                ensure(len(text)==len(row["text"]) and text==normalize(text,mode), "Invalid substitution")
                rows.append(dict(text=text))
                indices.append(i)
        tokenize(tokenizer,rows)
        updated = [(i,r) for i,r in zip(indices,rows,strict=True) if r["tokens"]!=original[i]["tokens"]]
        plans[mode] = dict(chars_changed=indices, indices=[i for i,_ in updated],
                           replacements=[r for _,r in updated])
    return plans


def replay(torch, model, tok, rows, saved):
    ensure(saved["records"]==remove_io(rows), "Changed test or tokens")
    raw = logits_pass(torch,model,tok,rows,WIDTH,12,"cuda",True,False)
    lengths = [x["length"] for x in rows]
    ensure(sum(lengths)==saved["tokens"] and len(raw[0])==saved["windows"], "Window count")
    result = independent_pool(*raw,lengths)
    checks = {}
    for fmt,x in zip(("first","whole"),result,strict=True):
        expected = np.array(saved["predictions"][fmt]["scores"])
        checks[fmt] = dict(max_error=float(np.max(abs(expected-x))),
                           changes=int(np.count_nonzero((expected>=0)!=(x>=0))))
        ensure(checks[fmt]["max_error"]<TOL and checks[fmt]["changes"]==0, "Inference drift")
    return result[1], checks


def inference(torch, model, tok, rows, plans, saved):
    base, check = replay(torch,model,tok,rows,saved)
    result = dict(replay=check, source=hexdigest(canonical(saved["records"])), baseline=base.tolist(),
                  variants={})
    for mode,plan in plans.items():
        ids, new = plan["indices"],plan["replacements"]
        values = base.copy()
        margin = 0.
        if ids:
            # Measure pure batch regrouping, separately from any character substitution.
            old = [rows[i] for i in ids]
            _,control = evaluate(torch,model,tok,old,WIDTH,12,"cuda",True,False)
            margin = float(np.max(np.abs(base[ids]-control)))
            ensure(margin<TOL and np.array_equal(control>=0,base[ids]>=0), "Batch drift")
            _,changed = evaluate(torch,model,tok,new,WIDTH,12,"cuda",True,False)
            values[ids] = changed
        result["variants"][mode] = dict(chars_changed=plan["chars_changed"], tokens_changed=ids,
                 text_sha=[hexdigest(r["text"].encode()) for r in new], sizes=[r["length"] for r in new],
                 regrouping=margin, scores=values.tolist())
    return result


def generate(root, target):
    import torch
    import transformers
    torch.set_num_threads(1)
    previous,seeds = lineage(root)
    path,spec = verified(root)
    tokenizer = ready(torch,transformers,path)
    samples, cfg = panel(root)
    files, tests = {},{}
    ensure(seeds==cfg["seeds"] and torch.cuda.is_available()
           and torch.cuda.mem_get_info()[0]>5*(1<<30), "Device or seed mismatch")
    for key in TRACKS:
        rows = (samples[key.split("-")[1]]["internal_test"] if key in INTERNAL
                else external(root,key,cfg["external"][key]))
        tokenize(tokenizer,rows)
        ensure(previous["tracks"][key]["test"] == hexdigest(canonical(identity(rows))), "Wrong split")
        tests[key] = (rows,alternatives(tokenizer,rows))
    seal(target/"design.json",dict(code=filehash(Path(__file__)), plan=filehash(root/NAME/"outcomes-final.json"),
              maps=MAPS, seeds=seeds, model=spec, tracks=list(TRACKS), tolerance=TOL))
    for arm in ARMS:
        val = samples[arm]["validation"]
        tokenize(tokenizer,val)
        for seed in seeds:
            folder, plan, stamp = frozen(root,arm,seed,True)
            ensure(plan["settings"]["model"]==spec and plan["settings"]["width"]==WIDTH
                   and plan["settings"]["fp32"] and plan["validation"]==remove_io(val)
                   and stamp["receipts"]==previous["fits"][folder.name]["receipts"], "Model drift")
            model = transformers.AutoModelForSequenceClassification.from_pretrained(
                str(path),num_labels=2,local_files_only=True)
            model.load_state_dict(torch.load(folder/"best-state.pt",map_location="cpu",weights_only=True))
            model.to("cuda").eval()
            labels = np.array([row["label"] for row in val])
            logits,_ = evaluate(torch,model,tokenizer,val,WIDTH,12,"cuda",False,False)
            cut = macro_threshold(labels,logits)
            auc = float(roc_auc_score(labels,logits))
            verdict = dict(folder=folder.name,expected=stamp,replayed_cut=cut,validation_prefix_auc=auc,
                           validation_prefix=logits.tolist())
            seal(target/folder.name/"validation.json",verdict)
            ensure(abs(cut-stamp["cut"])<TOL and math.isclose(auc,stamp["best"]["validation_auc_first"],
                   abs_tol=1e-12), "Original prefix validation disagrees")
            print("verified",folder.name,cut,auc,flush=True)
            for key, (rows, plans) in tests.items():
                dest = target/folder.name/(key+".json")
                original = folder/(key+".json")
                if not dest.exists():
                    item = inference(torch,model,tokenizer,rows,plans,read(original))
                    seal(dest,dict(item, source_file=filehash(original), design=filehash(target/"design.json")))
                item = read(dest)
                ensure(item["design"]==filehash(target/"design.json")
                       and item["source_file"]==filehash(original), "Stale score")
                files[dest.relative_to(target).as_posix()] = filehash(dest)
                print(folder.name,key,"error",item["replay"]["whole"]["max_error"],
                      "changed tokens",*[len(v["tokens_changed"]) for v in item["variants"].values()],flush=True)
            files[folder.name+"/validation.json"] = filehash(target/folder.name/"validation.json")
            del model
            gc.collect()
            torch.cuda.empty_cache()
    seal(target/"receipt.json",dict(design=filehash(target/"design.json"),files=files))


def changes(y, w, a, b):
    """Unchanged texts remain in the denominator of every estimate."""
    x0 = measure(y,a,w)
    x1 = measure(y,b,w)
    x0.update(metrics(y,a,0,w)[0])
    x1.update(metrics(y,b,0,w)[0])
    out = {k:x1[k]-x0[k] for k in x0}
    out["flips"] = w@((a>=0)!=(b>=0)).astype(float)/w.sum(axis=1)
    for k,i in (("h",0),("g",1)):
        mask = y==i
        weights = w[:,mask]
        shift = (b-a)[mask]
        out[k+"_shift"] = weights@shift/weights.sum(1)
        out[k+"_absolute"] = weights@abs(shift)/weights.sum(1)
    return out


def report(root, target):
    prev, seeds = lineage(root)
    receipt = read(target/"receipt.json")
    design = read(target/"design.json")
    ensure(receipt["design"]==filehash(target/"design.json") and design["code"]==filehash(Path(__file__))
           and design["plan"]==filehash(root/NAME/"outcomes-final.json")
           and all(filehash(target/k)==v for k,v in receipt["files"].items()), "Receipt mismatch")
    out = dict(receipt=filehash(target/"receipt.json"), tracks={})
    for key in TRACKS:
        docs = read(root/NAME/("v2-"+str(seeds[0]))/(key+".json"))["records"]
        y = np.array([d["label"] for d in docs],dtype=np.int32)
        w,spec = base_schedule(docs,y) if key in INTERNAL else schedule(docs,y,key)
        ensure(spec == prev["tracks"][key]["schedule"], "Draw mismatch")
        section = out["tracks"][key] = {}
        for mode in MAPS:
            counts, results = {},{}
            for arm in ARMS:
                group = []
                for seed in seeds:
                    name = arm+"-"+str(seed)
                    item = read(target/name/(key+".json"))
                    ensure(hexdigest(canonical(docs))==item["source"],"Changed observation")
                    alt = item["variants"][mode]
                    for s in ("chars_changed","tokens_changed"):
                        nums = np.bincount(y[alt[s]],minlength=2).tolist()
                        ensure(counts.setdefault(s,nums)==nums,"Changed assignment")
                    a,b = np.array(item["baseline"]), np.array(alt["scores"])
                    group.append(changes(y,w,a,b))
                results[arm] = {k:np.stack([item[k] for item in group]) for k in group[0]}
            results["difference"] = {k:m-results["v2"][k] for k,m in results["v38"].items()}
            summaries = {arm:{k:dict(mean=describe(x.mean(axis=0)),seeds=x[:,0].tolist())
                              for k,x in items.items()} for arm,items in results.items()}
            section[mode] = dict(counts=counts, changes=summaries)
            for arm in ARMS:
                print(key,mode,arm,"AUROC,F1,FPR,FNR,flips",
                      *[round(summaries[arm][k]["mean"]["point"],5) for k in
                        ("auroc","macro_f1","fpr","fnr","flips")],flush=True)
    seal(target/"summary.json",out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--report-only",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    target = root/NAME/ID
    os.umask(0o077)
    with lock(target/".lock"):
        if not args.report_only:
            generate(root,target)
        report(root, target)
