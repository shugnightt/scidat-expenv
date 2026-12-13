"""Test existing frozen detector states on independent scientific sources. No fitting."""
import argparse
import math
import os
from pathlib import Path

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, lock, read
from .detector_assets import verified
from .detector_transfer import MODEL_SEEDS, WIDTH, groups, read_panel, ready, tokenize, predictor
from .measured_panel import NAME, panel as matched
from .paired_outcomes import check_logits, identity, frozen as pair_frozen
from .replication import seal
from .science_panel import ID, N, ensure, panel, overlap
from .training_size import LARGE, growth
from .transfer_stats import REPETITIONS, OUTCOMES, describe, measure, frozen

ARMS = (LARGE,"v2","v38")
SEEDS = MODEL_SEEDS[:2]


def digest(item):
    return hexdigest(canonical(item))


def audit(root, tests, mode):
    if mode=="prior":
        train, val, _ = growth(root, read_panel, groups)
        samples = {LARGE:train+val}
    else:
        cohorts, _ = matched(root)
        samples = {k:v["train"]+v["validation"] for k,v in cohorts.items()}
    for arm, docs in samples.items():
        key = digest(identity(docs))
        dest = root/ID/NAME/(arm+"-overlap.json")
        signature = filehash(root/ID/"panel.json")
        if not dest.is_file():
            result = {}
            for lang, rows in tests.items():
                hits = overlap(docs,rows)
                result[lang] = dict(exact=sum(v["exact"] for v in hits),spans=hits)
                print("overlap",arm,lang,len(hits),"exact",result[lang]["exact"],flush=True)
            seal(dest,dict(panel=signature,input=key,comparison=result))
        receipt = read(dest)
        ensure(receipt["panel"]==signature and receipt["input"]==key,
               "Changed overlap calculation inputs")


def trial(root, arm, seed):
    if arm==LARGE:
        _, signature, _ = frozen(root,LARGE,seed,True)
        folder = root/"transfer60-v1"/(LARGE+"-"+str(seed))
        plan = read(folder/"plan.json")
        best = read(folder/"verification.json")["best"]
        spec = plan["method"]
        cut = read(folder/"validation.json")["predictions"]["whole"]["validation_macro_cut"]
        ensure(plan["width"]==WIDTH and plan["kernel"]==filehash(Path(__file__).with_name("detector_kernel.py")),
               "Changed detector kernel")
    else:
        folder, plan, info = pair_frozen(root,arm,seed,False)
        signature = info["receipts"]["fit"]
        best, cut = info["best"],info["cut"]
        spec = plan["settings"]["model"]
    check = root/ID/NAME/(arm+"-overlap.json")
    audit_record = read(check)
    ensure(audit_record["input"]==digest(identity(plan["train"]+plan["validation"])) and
           audit_record["panel"]==filehash(root/ID/"panel.json"),"Train and validation mismatch")
    state = folder/"best-state.pt"
    meta = dict(arm=arm,seed=seed,fit=signature,best=best,threshold=cut,
                panel=audit_record["panel"],overlap=filehash(check),state=filehash(state),
                code=filehash(Path(__file__)))
    return state,spec,meta


def infer(root, tests, arm, seed):
    import torch
    import transformers
    torch.set_num_threads(1)
    state,spec,meta = trial(root,arm,seed)
    path, identity_model = verified(root)
    ensure(identity_model==spec, "Checkpoint/tokenizer mismatch")
    destination = root/ID/NAME/state.parent.name
    if (destination/"checked.json").is_file():
        check(root,tests,arm,seed)
        return
    tok = ready(torch,transformers,path)
    for group in tests.values():
        tokenize(tok,group)
    ensure(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > (5 << 30),"Insufficient GPU memory")
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        str(path),num_labels=2,local_files_only=True)
    model.load_state_dict(torch.load(state,map_location="cpu",weights_only=True),strict=True)
    model.to("cuda").eval()
    outputs = {}
    for lang, rows in tests.items():
        target = destination/(lang+".json")
        if not target.is_file():
            pred = predictor(torch,model,tok,rows,meta["threshold"],"cuda")
            pred.update(registration=meta,windows=sum(math.ceil(r["length"]/WIDTH) for r in rows),
                        tokens=sum(r["length"] for r in rows))
            seal(target,pred)
        doc = read(target)
        ensure(identity(doc["records"])==identity(rows) and doc["registration"]==meta, "Changed sample")
        labels = np.asarray([r["label"] for r in rows],dtype=np.int32)
        for key in ("whole","first"):
            result = doc["predictions"][key]
            check_logits(result,labels,meta["threshold"])
            print("scientific",arm,seed,lang,key,round(result["auroc"],6),round(result["macro_f1"],6),
                  result["tn_fp_fn_tp"],"blocks",doc["windows"],flush=True)
        outputs[lang] = filehash(target)
    ensure(filehash(state)==meta["state"],"State changed")
    seal(destination/"checked.json",dict(files=outputs,trial=meta))


def check(root,tests,arm,seed):
    state,_,meta = trial(root,arm,seed)
    folder = root/ID/NAME/state.parent.name
    receipt = read(folder/"checked.json")
    ensure(receipt["trial"]==meta and set(receipt["files"])==set(tests), "Invalid inference receipt")
    out = {}
    for lang,rows in tests.items():
        target = folder/(lang+".json")
        ensure(filehash(target)==receipt["files"][lang],"Changed scientific predictions")
        values = read(target)
        ensure(identity(values["records"])==identity(rows) and values["registration"]==meta,
               "Wrong evaluation panel")
        out[lang]=values
    return out,meta


def weights(rows,lang):
    seed = int(digest([ID,lang,"repeat"])[:16],16)
    rng = np.random.default_rng(seed)
    y = np.array([r["label"] for r in rows],dtype=np.int32)
    w = np.ones((REPETITIONS+1,len(rows)),dtype=np.int16)
    if lang=="en":
        ensure(all(a["group"]==b["group"] and (a["label"],b["label"])==(0,1)
                   for a,b in zip(rows[::2],rows[1::2],strict=True)),"Unmatched FARS pair")
        w[1:] = np.repeat(rng.multinomial(N,np.full(N,1/N),size=REPETITIONS),2,axis=1)
    else:
        for i in (0,1):
            w[1:,y==i] = rng.multinomial(N,np.full(N,1/N),size=REPETITIONS)
    ensure(np.all(w@y==N) and np.all(w.sum(1)==2*N), "Bootstrap imbalance")
    return y,w,dict(seed=seed,sha256=hexdigest(w.astype("<i2").tobytes()))


def report(root,tests,arms,mode):
    matches = {(arm,seed):check(root,tests,arm,seed) for arm in arms for seed in SEEDS}
    summary = dict(tests={},fits={a+"-"+str(s):x[1] for (a,s),x in matches.items()})
    for lang,rows in tests.items():
        y,w,registration = weights(rows,lang)
        length = np.array([r["characters"] for r in rows])
        target = dict(schedule=registration,length_auc=describe(measure(y,-length,w)["auroc"]))
        summary["tests"][lang] = target
        for key in ("whole","first"):
            values = {}
            detail = dict(points={},average={},difference={})
            for (arm,seed),(data,plan) in matches.items():
                record = data[lang]["predictions"][key]
                s = check_logits(record,y,plan["threshold"])
                table = measure(y,s,w)
                ensure(all(math.isclose(record[k],table[k][0],rel_tol=0,abs_tol=1e-12) for k in OUTCOMES),
                       "Score mismatch")
                if lang=="en":
                    wins = (s[1::2]>s[::2])+0.5*(s[1::2]==s[::2])
                    table["within_topic"] = (w[:,::2]@wins)/N
                point = {k:v for k,v in record.items() if k!="scores"}
                point.update(intervals={k:describe(v) for k,v in table.items()})
                detail["points"][arm+"-"+str(seed)] = point
                values[arm,seed] = table
            metrics = tuple(values[arms[0],SEEDS[0]])
            for arm in arms:
                detail["average"][arm] = {k:describe(np.mean([values[arm,s][k] for s in SEEDS],axis=0))
                                          for k in metrics}
            if len(arms)==2:
                for k in metrics:
                    diff = np.stack([values["v38",s][k]-values["v2",s][k] for s in SEEDS])
                    detail["difference"][k]=dict(mean=describe(diff.mean(0)),
                                                  by_seed=[describe(x) for x in diff])
            target[key]=detail
            print("report",lang,key,{arm:[round(v["point"],5) for v in m.values()]
                  for arm,m in detail["average"].items()},flush=True)
    if mode=="final":
        matched(root,True)
        summary["archive_check"]=filehash(root/NAME/"archive-check.json")
    seal(root/ID/NAME/("report-"+mode+".json"),summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("action",choices=("audit","predict","report"))
    parser.add_argument("mode",choices=("prior","paired","final"))
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    arms = ARMS[:1] if args.mode=="prior" else ARMS[1:]
    tests = panel(root)
    if args.action=="predict":
        ensure(args.arm in arms and args.seed is not None, "Select a registered fit")
        with lock(root/"checks/detector-transfer.lock"):
            infer(root,tests,args.arm,args.seed)
    else:
        with lock(root/"checks/science-panel.lock"):
            if args.action=="audit":
                audit(root,tests,args.mode)
            else:
                report(root,tests,arms,args.mode)
