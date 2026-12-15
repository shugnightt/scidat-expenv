"""Two blinded orientations per completed pair, fresh discovery assignments."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import os
from pathlib import Path

from generation.protocol import settings
from generation.records import digest
from pipeline.io import filehash, hexdigest, lock, read, safe_parts
from .cross_order import contrast
from .materialize import PROSPECTIVE
from .order_review import collect
from .prospective import audit
from .purpose_outcomes import decision, CHECKS, overview, SCORES
from .purpose_reader import history, request, SCHEMA, PARALLEL
from .replication import seal, ensure
from .writer_review import with_vote

ID = "discovery-reading-44-v1"
MODES = ("discovery-base", "discovery-materials", "discovery-task")
LEVELS = (*CHECKS, "vote")


def orders(documents):
    strata = defaultdict(list)
    for sid, d in documents.items():
        strata[d["lang"], d["quintile"]].append(sid)
    ensure({k:len(v) for k,v in strata.items()} ==
           {(l,q):12 for l in ("ru","en") for q in range(1,6)}, "Require original 120")
    return {i for ids in strata.values() for i in sorted(ids,key=lambda s:digest([ID,"order",s]))[::2]}


def source(root, mode):
    name = PROSPECTIVE[mode][0]
    base = root/"lab/runs"/name/"result"
    cert = audit(root, mode, False)
    docs = read(base/"input/manifest.json")["documents"]
    assigned = {d["source_id"]:{k:d[k] for k in ("lang","quintile","sha256","duplicate_group")}
                for d in docs}
    rows = read(base/"cohort.json")
    pairs, loss = {}, {}
    for row in rows:
        sid = row["source_id"]
        doc = assigned[sid]
        if row["status"] == "excluded":
            loss[sid] = row["reason"]
            continue
        pair = tuple(base.joinpath(*safe_parts(row[k+"_path"])).read_bytes().decode()
                     for k in ("source", "article"))
        ensure(row["status"] == "ok" and row["article_meta"]["finish_reason"] == "stop" and
               [hexdigest(t.encode()) for t in pair] == [doc["sha256"],row["article_sha256"]],
               "Incomplete or different text")
        pairs[sid] = pair
    ensure(len(assigned) == len(docs) == len(rows) == len(pairs) + len(loss)
           and set(assigned) == set(pairs) | set(loss), "Missing assignment")
    return name, assigned, pairs, loss, digest(cert)


def cases(name, assigned, pairs, reader, template):
    flip_set = orders(assigned)
    for sid, pair in pairs.items():
        lang = assigned[sid]["lang"]
        ensure(hexdigest(pair[0].encode()) == assigned[sid]["sha256"], "Wrong source")
        for reverse in (False,True):
            key = digest([ID,name,sid,reverse])
            flip = (sid in flip_set) != reverse
            meta = dict(run=name, sid=sid, lang=lang, flip=flip, repeat=reverse,
                        h=assigned[sid]["sha256"], g=hexdigest(pair[1].encode()))
            ordered = pair[::-1] if flip else pair
            body = request(reader, template, lang, ordered)
            ensure(json.loads(body["messages"][-1]["content"]) == dict(A=ordered[0],B=ordered[1]),
                   "Wrong orientation or truncated pair")
            yield key, meta, ordered, body


def prepare(root, target, modes=MODES):
    cfg = settings({})
    template = read(SCHEMA)
    reader = dict(model=cfg["model"],stream=True,stream_options=dict(include_usage=True),
                  reasoning_effort="low",chat_template_kwargs=dict(thinking=True),
                  seed=42,max_completion_tokens=65536)
    ensure(cfg["concurrency"] == PARALLEL == 20 and reader["seed"] == cfg["seed"], "Reader configuration")
    info = dict(id=ID, reader=reader, template=filehash(SCHEMA), concurrency=PARALLEL,
                deadline=7200, provider_profile=digest(cfg), code=filehash(Path(__file__)),
                names=[], audits={}, excluded={}, items={}, signatures={})
    inputs, items = {}, {}
    for mode in modes:
        name, assigned, pairs, lost, proof = source(root, mode)
        ensure(info.setdefault("assigned",assigned) == assigned and name not in info["names"],
               "Assignment drift or repeated arm")
        info["names"].append(name)
        info["audits"][name], info["excluded"][name] = proof, lost
        for key, meta, pair, body in cases(name, assigned, pairs, reader, template):
            ensure(key not in items, "Duplicate assessment")
            signature = digest(body)
            past = history(target/"answers"/key,signature)
            ensure(all(r["key"] == key for r in past), "Wrong history")
            inputs[key] = body
            items[key] = (meta, pair)
            info["items"][key], info["signatures"][key] = meta, signature
    ensure(len(items) == 2*sum(120-len(v) for v in info["excluded"].values()), "Cardinality")
    print("prepared",info["names"],len(items),"readings",flush=True)
    if modes == MODES:
        seal(target/"design.json",info)
    return cfg, info, inputs, items


def on_common(ids, arms, check):
    shared = [i for i in ids if all(seq.get(i,{}).get(check,False)
                                    for pair in arms.values() for seq in pair)]
    counts = {}
    for name, pair in arms.items():
        metrics = {}
        for metric in (*SCORES,"gap_h","gap_unclear"):
            totals = [sum(seq[i][metric] for seq in pair) for i in shared]
            metrics[metric] = [totals.count(n) for n in range(3)]
        counts[name] = metrics
    return dict(n=len(shared),ids=shared,counts=counts)


def arm_counts(ids, pair, check):
    complete = [i for i in ids if all(seq.get(i,{}).get(check) for seq in pair)]
    results = {}
    for metric in (*SCORES,"gap_h","gap_unclear"):
        hg, gh = [], []
        for i in complete:
            a,b = pair[0][i], pair[1][i]
            ensure(a["flip"] != b["flip"], "Repeated order")
            if a["flip"]:
                a,b = b,a
            hg.append(int(a[metric]))
            gh.append(int(b[metric]))
        results[metric] = [sum((a,b)==cell for a,b in zip(hg,gh,strict=True))
                           for cell in ((0,0),(0,1),(1,0),(1,1))]
    return dict(n=len(complete), cells=results)


def evaluate(target, info, items):
    template = read(SCHEMA)
    answers = {name:[{},{}] for name in info["names"]}
    states, histories = Counter(), {}
    for key, (meta, pair) in items.items():
        folder = target/"answers"/key
        obs = decision(folder, key, meta, info["reader"], template, pair)
        ensure(info["signatures"][key] == obs["signature"], "Reader payload changed")
        logs = history(folder, obs["signature"])
        histories[key] = digest(logs)
        entry = with_vote(obs,logs[-1],template["schema"])
        answers[meta["run"]][int(meta["repeat"])][meta["sid"]] = entry
        states[entry.get("error","parsed")] += 1
    result = dict(design=filehash(target/"design.json"), observations=answers, states=dict(states),
                  histories=histories, scopes={})
    print("states",dict(states))
    for scope in ("all","ru","en"):
        ids = sorted(i for i,d in info["assigned"].items() if scope=="all" or d["lang"]==scope)
        report = result["scopes"][scope] = dict(arms={}, joint={}, pairwise={})
        for name, pair in answers.items():
            report["arms"][name] = dict(overview=overview(ids,*pair),
                                         orders={k:arm_counts(ids,pair,k) for k in LEVELS})
        for k in LEVELS:
            data = on_common(ids,answers,k)
            report["joint"][k] = data
            print(scope,k,data["n"],*[data["counts"][n]["together"] for n in answers], flush=True)
        for a,b in combinations(answers,2):
            report["pairwise"][a+"/"+b] = {k:contrast(ids,answers[a],answers[b],k) for k in LEVELS}
    seal(target/"readings.json", result)


def finalize(root, target, info):
    proof = dict(design=filehash(target/"design.json"), readings=filehash(target/"readings.json"),
                 archives={})
    for mode in MODES:
        name = PROSPECTIVE[mode][0]
        path = root/"assessment/prospective-v1"/name/"final.json"
        cert = audit(root,mode,True)
        ensure(cert == read(path) and cert["archived"] and cert["archive"], "Archive drift")
        del cert["archive"]
        cert["archived"] = False
        ensure(digest(cert) == info["audits"][name], "Parents changed after reading")
        proof["archives"][name] = filehash(path)
    seal(target/"final.json",proof)
    print("verified all archives and readings",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("phase",choices=("check","prepare","read","report","final"))
    parser.add_argument("--mode",choices=MODES)
    args = parser.parse_args()
    ensure((args.phase == "check") == bool(args.mode), "Single mode only for offline check")
    root = args.root.resolve(strict=True)
    target = root/"reviews"/ID
    os.umask(0o077)
    with lock(target/".lock"):
        cfg, info, inputs, items = prepare(root,target,(args.mode,) if args.mode else MODES)
        if args.phase == "read":
            collect(root,target,cfg,inputs)
        if args.phase in ("read","report","final"):
            evaluate(target, info, items)
        if args.phase == "final":
            finalize(root,target,info)


if __name__ == "__main__":
    main()
