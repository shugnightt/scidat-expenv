"""Independent spot replay from archived bytes through pinned weights to all five measures."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import random
import statistics

import numpy as np
from scipy.spatial.distance import pdist, squareform

from measurement.encoders import ASSETS, model_directory
from pipeline.io import canonical, filehash, hexdigest, lock, read
from pipeline.segment_source import documents, open_parent
from transforms.dictionaries import checked, lookup, FILES
from transforms.lexical import inventory
from .replication import FRESH, seal, ensure

ID = "numeric-replay-15-v2"
RUNS = (FRESH, "iter042-plain120-v1")
ORIGINS = ("human","generated")
LIMIT = 13000
TOL = 1e-8


def digest(obj):
    return hexdigest(canonical(obj))


def rng_seed(*parts):
    return int(hexdigest(b"\0".join(str(p).encode() for p in parts))[:16],16)


def require_close(x, y, label, residuals, tol=TOL):
    ensure(x is not None and y is not None, "Missing " + label)
    a, b = np.asarray(x,dtype=float), np.asarray(y,dtype=float)
    ensure(a.shape==b.shape and a.size and np.isfinite(a).all() and np.isfinite(b).all(), "Shape " + label)
    error = float(np.max(np.abs(a-b)))
    residuals[label] = max(residuals.get(label,0.), error)
    ensure(error <= tol, f"Replay mismatch in {label}: {error:.12g}")


def prim(d):
    """Dense Prim from one vertex. Zero edges between duplicates are valid."""
    n = len(d)
    ensure(d.shape==(n,n) and n>0, "Empty or non-square distance matrix")
    best = d[0].copy()
    best[0] = -1.
    edges = []
    for _ in range(n-1):
        active = np.where(best>=0,best,np.inf)
        index = int(active.argmin())
        edges.append(float(active[index]))
        np.minimum(best,d[index],out=best)
        best[index] = -1.
    return math.fsum(edges)


def ols(x,y):
    a,b = list(map(math.log,x)),list(map(math.log,y))
    return statistics.covariance(a,b)/statistics.variance(a)


def global_measures(d, seed, row, errors):
    n = len(d)
    sizes = [round(24*(n/24)**(j/7)) for j in range(8)]
    fit = row["fits"]["phd"]
    ensure(fit["n_points"]==n and fit["seed"]==seed and fit["alpha"]==1 and
           [r["n"] for r in fit["scales"]]==sizes, "Global PHD scales")
    rng = np.random.Generator(np.random.PCG64(seed))
    means = []
    for size, data in zip(sizes,fit["scales"],strict=True):
        values = []
        if n==size:
            values.append(prim(d))
        else:
            for _ in range(3):
                idx = rng.choice(n,size,replace=False)
                values.append(prim(d[np.ix_(idx,idx)]))
        require_close(values,data["energies"],"global_mst",errors)
        means.append(statistics.mean(values))
    slope = ols(sizes,means)
    require_close(slope,fit["slope"],"global_slope",errors)
    require_close(1/(1-slope),row["phd"],"global_phd",errors)
    neighbours = np.empty((n,20))
    for i in range(0,n,128):
        neighbours[i:i+128] = np.sort(d[i:i+128],axis=1)[:,1:21]
    ensure(np.all(neighbours>0),"MLE duplicate, inspect before proceeding")
    observed = row["fits"]["mle"]["by_k"]
    by_k = []
    for k,data in zip((10,15,20),observed,strict=True):
        ensure(k==data["k"],"MLE k")
        vals = [(k-1)/math.fsum(math.log(t[k-1])-math.log(x) for x in t[:k-1]) for t in neighbours]
        by_k.append(statistics.mean(vals))
        require_close(by_k[-1],data["value"],"mle_"+str(k),errors)
    require_close(statistics.mean(by_k),row["mle"],"mle",errors)


def verified_payload(obj):
    ensure(digest(obj["value"])==obj["payload_sha256"],"Payload SHA")
    return obj["value"]


def local_measures(parent,d,base_seed,row,offsets,errors):
    n = len(d)
    starts = sorted(set(range(0,n-99,32))|{n-100})
    checkpoints = row["windows"]
    ensure([p["start"] for p in checkpoints]==starts and starts[-1]+100==n,"Window coverage")
    values = []
    probes = {0,len(starts)//2,len(starts)-1}
    sizes = list(range(40,100,8))
    for j,item in enumerate(checkpoints):
        start = starts[j]
        end = start+100
        seed = rng_seed(base_seed,"window",start,end)
        fit = item["fit"]
        ensure(item["end"]==end and fit["n_points"]==100 and fit["seed"]==seed
               and fit["sizes"]==sizes and len(fit["rounds"])==3
               and item["char_start"]==min(a for a,b in offsets[start:end])
               and item["char_end"]==max(b for a,b in offsets[start:end]),"Window identity")
        if j in probes:
            detail = verified_payload(parent.json(fit["details_file"]))[fit["details_index"]]
            ensure(detail["start"]==start and detail["end"]==end and detail["value"]==item["value"],
                   "Wrong window payload")
            rounds = detail["fit"]["rounds"]
        else:
            rounds = fit["rounds"]
        slopes = []
        for number,trial in enumerate(rounds):
            key = rng_seed(seed,"independent_round",number)
            ensure(key==trial["seed"],"Window seed")
            if j in probes:
                rng = np.random.Generator(np.random.PCG64(key))
                median = []
                for size, expected in zip(sizes,trial["energies"],strict=True):
                    draws = []
                    for _ in range(7):
                        subset = start + rng.choice(100,size,replace=False)
                        draws.append(prim(d[np.ix_(subset,subset)]))
                    require_close(draws,expected,"local_mst",errors)
                    median.append(statistics.median(draws))
                slope = ols(sizes,median)
                require_close(slope,trial["slope"],"local_slope",errors)
                require_close(slope,fit["rounds"][number]["slope"],"compact_slope",errors)
            else:
                slope = trial["slope"]
            slopes.append(slope)
        estimate = 1/(1-statistics.mean(slopes))
        require_close(estimate,item["value"],"window",errors)
        values.append(estimate)
    require_close(statistics.mean(values),row["tts"],"tts",errors)
    return dict(windows=len(values),probes=sorted(probes),trees=len(probes)*168)


def intervals(n):
    """The boundary lies halfway through the overlap of two adjacent contexts."""
    ensure(n>0,"Empty encoder input")
    starts = [0]
    while starts[-1]+510<n:
        starts.append(min(starts[-1]+382,n-510))
    owned = 0
    bounds = []
    for j,x in enumerate(starts):
        end = min(x+510,n)
        stop = end if end==n else end-(end-starts[j+1]+1)//2
        ensure(x<=owned<stop<=end,"Invalid ownership")
        bounds.append([x,end,owned,stop])
        owned = stop
    ensure(owned==n,"Lost final token")
    return bounds


def hidden(torch, tokenizer, model, text, provenance):
    encoded = tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,
                        padding=False,truncation=False,verbose=False)
    ids = encoded["input_ids"]
    n = len(ids)
    span = intervals(n)
    ensure(provenance["input_sha256"]==hexdigest(text.encode())
           and provenance["token_ids_sha256"]==hexdigest(np.asarray(ids,dtype="<u8").tobytes())
           and provenance["blocks"]==span and provenance["n_tokens"]==n==provenance["tokens_covered"]
           and provenance["truncated_tokens"]==0 and provenance["device"].startswith("cuda"),
           "Changed tokenization or coverage")
    pieces = []
    with torch.inference_mode():
        for i in range(0,len(span),4):
            chunk = span[i:i+4]
            batch = [[tokenizer.bos_token_id,*ids[a:b],tokenizer.eos_token_id] for a,b,_,_ in chunk]
            inputs = torch.tensor(batch,dtype=torch.long,device="cuda")
            output = model(input_ids=inputs,attention_mask=torch.ones_like(inputs)).last_hidden_state.cpu().numpy()
            for j,(a,b,lo,hi) in enumerate(chunk):
                pieces.append(output[j,1:1+b-a][lo-a:hi-a])
    data = np.concatenate(pieces,axis=0)
    ensure(len(data)==n and np.isfinite(data).all(), "Lost tokens or nonfinite vectors")
    return data,encoded["offset_mapping"]


def rebuild(text, row, change, vocab):
    sid,origin,lang = (row[k] for k in ("source_id","origin","lang"))
    ensure(all(change[k]==row[k] for k in ("source_id","origin","lang","text_sha256")) and
           change["signature"]==row["transformation_signature"] and
           change["lexical_profile"]=="eligible_words_v1" and change["lexicon_sha256"]==FILES[lang][2],
           "Changed transformation")
    def stream(code):
        value = int(digest([42,sid,origin,lang,code])[:16],16)
        ensure(value==change["operation_seeds"][code], "Operation seed")
        return random.Random(value)

    spans = change["spans"]
    n = len(spans)
    selected = sorted(stream("reverse").sample(range(n),round(.7*n)))
    permutation = list(range(n))
    for k,j in enumerate(selected):
        permutation[j] = selected[-1-k]
    ensure(n==change["sentence_count"] and selected==change["selected_slots"]
           and permutation==change["sentence_order"] and sorted(permutation)==list(range(n)), "Sentence order")
    chunks,tail = [],0
    for (a,b),j in zip(spans,permutation,strict=True):
        ensure(tail<=a<b<=len(text) and not text[tail:a].strip(), "SaT gaps")
        s,t = spans[j]
        chunks.append(text[tail:a]+text[s:t])
        tail = b
    ensure(not text[tail:].strip(), "SaT tail")
    order = "".join(chunks)+text[tail:]
    words, choices = inventory(text,vocab)
    rng = stream("eligible_words")
    chosen = sorted(rng.sample(sorted(choices),round(.7*len(choices))))
    edits = [[*words[i],rng.choice(choices[i])] for i in chosen]
    trace = change["perturbation_trace"]
    ensure(edits==change["substitutions"]==trace["substitutions"]
           and chosen==trace["selected_positions"] and len(words)==trace["N"]
           and len(choices)==trace["A"] and len(edits)==trace["k"], "Substitution mismatch")
    chunks = list(text)
    for a,b,s in reversed(edits):
        chunks[a:b] = [s]
    replaced = "".join(chunks)
    for name,value in (("perturbed",replaced),("shuffled",order)):
        ensure(change[name]==value and hexdigest(value.encode())==change[name+"_sha256"],
               "Changed content "+name)
    return dict(original=text,perturbed=replaced,shuffled=order)


def select(rows):
    groups = defaultdict(list)
    for r in rows:
        n = r["token_coverage"]["n_tokens"]
        groups[r["lang"],r["origin"],8*n*n>96*1024**2].append((n,r["source_id"]))
    chosen = []
    for lang in ("ru","en"):
        for origin in ORIGINS:
            regimes = ((False,1500),(True,3850)) if lang=="en" else ((True,0),(True,11500))
            for large,target in regimes:
                candidates = [(n,sid) for n,sid in groups[lang,origin,large] if (sid,origin) not in chosen]
                ensure(candidates, "Missing sample from a distance regime")
                n,sid = min(candidates,key=lambda v:(abs(v[0]-target),v[1]))
                ensure(1000<=n<=LIMIT,"Outside memory or window range, document exception")
                chosen.append((sid,origin))
    ensure(len(set(chosen))==8,"Repeated audit unit")
    return chosen


def load_audit(parent):
    method = parent.json("measurement-checkpoints/method.json")
    root = Path(__file__).resolve().parents[1]
    expected = read(root/"profiles/final.json")
    ensure(method["mode"]=="live" and method["settings"]==expected["measurement"]
           and method["models"]==ASSETS and method["transformations"]==expected["transforms"]
           and all(v==filehash(root/"measurement"/k) for k,v in method["code_sha256"].items()),
           "Measurement profile changed")
    by_key = {(d["source_id"],d["origin"]):d for d in documents(parent)}
    measures = parent.json("measurements.json")
    records = {(d["source_id"],d["origin"]):d for d in measures}
    ensure(len(records)==len(measures) and by_key.keys()<=records.keys(), "Official measurements missing")
    chosen = select([records[k] for k in by_key])
    inputs = []
    for key in chosen:
        doc,row = by_key[key],records[key]
        text = parent.bytes(doc["article_path"]).decode()
        ensure(row["text_sha256"]==doc["article_sha256"] and row["measurement_signature"]==digest(method)
               and row["lang"]==doc["lang"] and row["status"]=="ok", "Mismatch with official pair")
        inputs.append((row,text))
    return method,inputs


def topology(parent,torch,tokenizer,model,row,text,result):
    points,offs = hidden(torch,tokenizer,model,text,row["token_coverage"])
    n = len(points)
    seed = int(digest([42,row["source_id"],row["origin"],row["lang"],"topology"])[:16],16)
    base_seed = rng_seed(seed,row["text_sha256"])
    d = squareform(pdist(points.astype(float)))
    res = result["errors"]
    global_measures(d,rng_seed(base_seed,"global"),row,res)
    info = local_measures(parent,d,base_seed,row,offs,res)
    result.update(tokens=n,tiled=8*n*n>96*1024**2,**info)


def embeddings(parent,torch,tokenizer,model,row,text,result,vocab):
    source = parent.json("transformations/"+row["transformation_signature"]+".json")
    checksum = source.pop("payload_sha256")
    ensure(checksum==digest(source), "Changed transformation checkpoint")
    texts = rebuild(text,row,source,vocab)
    base = "measurement-checkpoints/"+digest([row["source_id"],row["origin"]])+"/"
    result.update(words=source["token_count"], changed=len(source["substitutions"]),
                  sentences=source["sentence_count"],e5={})
    pooled = {}
    for kind,value in texts.items():
        coverage = row["e5_coverage"][kind]
        vectors,_ = hidden(torch,tokenizer,model,value,coverage)
        result["e5"][kind] = len(vectors)
        mean = vectors.astype(float).mean(axis=0)
        pooled[kind] = mean/math.sqrt(math.fsum(mean*mean))
        path = base+"e5-full-"+hexdigest(value.encode())+".json"
        prior = verified_payload(parent.json(path))
        require_close(pooled[kind],prior["vector"],"embedding",result["errors"])
    for kind,key in (("perturbed","perturbation"),("shuffled","shuffle")):
        x = 1-math.fsum(pooled["original"]*pooled[kind])
        require_close(x,row[key],key,result["errors"])


def run_audit(root,name):
    import run
    run.runtime_environment(False)
    import torch
    import transformers
    torch.set_num_threads(1)
    ensure(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>5*(1<<30),"GPU capacity")
    with open_parent(root/"lab/exports"/(name+".zip")) as parent:
        ensure(parent.run_id==name and not parent.conditions["synthetic"],"Archive identity")
        method,inputs = load_audit(parent)
        report = dict(archive=parent.lineage,method=digest(method),kernel=filehash(Path(__file__)),
                      torch=str(torch.__version__),transformers=transformers.__version__,
                      numpy=np.__version__,tolerance=TOL,items=[])
        for row,text in inputs:
            report["items"].append(dict(sid=row["source_id"],origin=row["origin"],lang=row["lang"],
                                        sha=hexdigest(text.encode()),errors={}))
        for role in ("token","text"):
            path = model_directory(ASSETS[role],offline=True)
            tokenizer = transformers.AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
            model = transformers.AutoModel.from_pretrained(path,local_files_only=True,use_safetensors=True,
                              add_pooling_layer=False,torch_dtype=torch.float32).cuda().eval()
            vocab = {}
            for (row,text),result in zip(inputs,report["items"],strict=True):
                if role=="token":
                    topology(parent,torch,tokenizer,model,row,text,result)
                else:
                    lang = row["lang"]
                    if lang not in vocab:
                        vocab[lang] = lookup(lang,checked(lang))
                    embeddings(parent,torch,tokenizer,model,row,text,result,vocab[lang])
                print(role,result["lang"],result["origin"],result["tokens"],result["windows"],
                      max(result["errors"].values()),flush=True)
            del model
            torch.cuda.empty_cache()
        keys = set(report["items"][0]["errors"])
        report["maxima"] = {k:max(d["errors"][k] for d in report["items"]) for k in keys}
        print("verified",name,report["maxima"],flush=True)
        seal(root/"assessment"/ID/(name+".json"),report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("name",choices=RUNS)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"assessment"/ID/".lock"):
        run_audit(root,args.name)
