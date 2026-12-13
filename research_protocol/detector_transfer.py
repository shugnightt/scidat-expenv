"""Train the specified mDeBERTa on a complete 60-pair arm and evaluate on fixed external tests."""
import argparse
from collections import Counter
import csv
from io import StringIO
import math
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import unicodedata

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, save
from pipeline.segment_source import open_parent
from research_reproduction.benchmark import _observations
from research_reproduction.sampling import checked_manifest
from .assessment import ensure
from .detector_assets import verified
from .detector_kernel import fit_detector, macro_threshold, evaluate, macro_f1, encode_batch
from .delivery_audit import project
from .training_size import LARGE, growth

MODEL_SEEDS = (20261212087, 20261212088, 20261212089)
TRACKS = ("llmtrace-ru", "llmtrace-en")
WIDTH = 510


def normal_hash(text):
    return hexdigest(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode())


def read_panel(root, name):
    archive = root / 'lab/exports' / (identifier(name) + '.zip')
    rows = []
    with open_parent(archive) as parent:
        ensure(not parent.conditions['synthetic'] and parent.run_id == name, "Unverified generator")
        source = {r["source_id"]:r for r in parent.json("input/manifest.json")["documents"]}
        ok = {r["source_id"] for r in csv.DictReader(
            StringIO(parent.bytes("tables/memberships.csv").decode('utf-8-sig'))) if r['status'] == 'ok'}
        ensure(len(ok) == len(source) == 60, "Needs a complete 60-pair panel. Never fill gaps.")
        for row in sorted(parent.json("cohort.json"), key=lambda r:r["source_id"]):
            sid = row['source_id']
            d = source[sid]
            ensure(sid in ok and row['lang'] == d["lang"] and row['status'] == 'ok' and not d["is_test"]
                   and row['article_meta']['finish_reason'] == 'stop', "Unexpected panel member")
            for label, item in enumerate(('source','article')):
                text = parent.bytes(row[item + '_path']).decode()
                digest = hexdigest(text.encode())
                ensure(digest == row[item + '_sha256'] and (label or digest == d['sha256']), "Document mismatch")
                rows.append(dict(source_id=sid, lang=d["lang"], label=label, group=d['duplicate_group'],
                                 text=text, sha=digest, quintile=d["quintile"]))
        lineage = parent.lineage
    ensure(len({r['group'] for r in rows}) == 60 and len(rows) == 120, 'Duplicate group or missing parent')
    return rows, lineage


def groups(rows):
    by_cell = {}
    for r in rows:
        by_cell.setdefault((r['lang'], r['quintile']), set()).add(r['source_id'])
    ensure(len(by_cell) == 10 and all(len(g) == 6 for g in by_cell.values()), 'Invalid stratum')
    def key(sid):
        return hexdigest(('transfer60-continuation-v1/' + sid).encode())
    val_ids = {min(g, key=key) for g in by_cell.values()}
    a = [r for r in rows if r['source_id'] not in val_ids]
    b = [r for r in rows if r['source_id'] in val_ids]
    ensure(len(a) == 100 and len(b) == 20 and not {r['group'] for r in a} & {r['group'] for r in b},
           "Parent leakage")
    return a, b


def external(root, track):
    path = root / 'external/runs'
    first = checked_manifest(path / 'registered-official-a-v1/datasets' / track)
    folder = path / 'scidat-official-trace-v1/datasets' / track
    current = checked_manifest(folder)
    ensure(first["manifest_sha256"] == current["manifest_sha256"] and first["seed"] == 42,
           "External sample changed")
    rows = []
    for doc, sample in zip(first["documents"], _observations(folder, current), strict=True):
        ensure(doc["split"] == 'test' and doc['language'] == track.split('-')[-1], "Wrong test")
        rows.append(dict(source_id=sample['source_id'], label=int(doc['label'] == 'machine'),
                         sha=doc['text_sha256'], lang=doc['language'], text=sample['text'],
                         group=str(doc['topic_id']) if doc.get('topic_id') is not None else sample['source_id']))
    ensure(Counter(r['label'] for r in rows) == {0:500, 1:500}, "Missing test documents")
    return rows, first['manifest_sha256']


def remove_io(rows):
    return [{k:v for k,v in r.items() if k not in ('tokens','text')} for r in rows]


def predictor(torch, model, tokenizer, samples, cut, device):
    first, full = evaluate(torch, model, tokenizer, samples, WIDTH, 12, device, True, False)
    labels = np.asarray([r["label"] for r in samples], dtype=int)
    results = {}
    for how, score in (('whole',full), ('first',first)):
        ensure(np.isfinite(score).all(), "Nonfinite logit")
        pred = (score >= 0).astype(int)
        cm = np.bincount(2*labels + pred, minlength=4)
        tn, fp, fn, tp = cm
        results[how] = dict(auroc=float(roc_auc_score(labels, score)), macro_f1=macro_f1(labels, pred),
                            accuracy=float(np.mean(labels==pred)), ai_f1=float(2*tp / max(1,2*tp+fp+fn)),
                            validation_macro_cut=float(cut), macro_f1_at_validation_cut=macro_f1(labels, score>=cut),
                            tn_fp_fn_tp=cm.tolist(), scores=score.tolist())
    return dict(records=remove_io(samples), predictions=results)


def tokenize(tokenizer, rows):
    for row in rows:
        tokens = tokenizer(row['text'], add_special_tokens=False, truncation=False,
                           return_attention_mask=False, verbose=False).input_ids
        ensure(tokens, "Empty detector input")
        row.update(tokens=tokens, length=len(tokens))


def ready(torch, transformers, path):
    config = transformers.AutoConfig.from_pretrained(str(path), local_files_only=True)
    ensure(config.model_type == "deberta-v2" and config.max_position_embeddings == 512, "Architecture")
    tok = transformers.AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    ensure(tok.num_special_tokens_to_add(pair=False) == 2, "Special positions")
    check = encode_batch(tok, [[93] * WIDTH, [81]], 'cpu')
    ensure(check.input_ids.shape == (2, 512) and check.attention_mask.sum().item() == 515, "Batch masking")
    return tok


def trial(root, name, seed, check_only):
    import torch
    import transformers
    torch.set_num_threads(1)
    model_path, spec = verified(root)
    tok = ready(torch, transformers, model_path)
    if name == LARGE:
        train, val, lineage = growth(root, read_panel, groups)
        panel = train + val
    else:
        panel, lineage = read_panel(root, name)
        train, val = groups(panel)
    expected_updates = 750 if name == LARGE else 125
    ensure(len(train) * 5 == expected_updates * 4 and len(val) == 20, "Unexpected training counts")
    other, external_sha = {}, {}
    for track in TRACKS:
        other[track], external_sha[track] = external(root, track)
    corpus = {normal_hash(r['text']) for r in panel}
    ensure(len(corpus) == len(panel), 'Panel duplicates')
    for track, test in other.items():
        ensure(not corpus.intersection(normal_hash(r['text']) for r in test), "Normalized train/test overlap")
    widths = {}
    for label, subset in dict(train=train, validation=val, **other).items():
        tokenize(tok, subset)
        lengths = [x['length'] for x in subset]
        widths[label] = dict(n=len(lengths), tokens=sum(lengths),
                             windows=sum(math.ceil(n / WIDTH) for n in lengths), above=sum(n>WIDTH for n in lengths))
    trial_id = identifier(name) + '-' + str(seed)
    directory = root / 'transfer60-v1' / trial_id
    plan = dict(run=name, source=lineage, train=remove_io(train), validation=remove_io(val),
                seed=seed, code=filehash(Path(__file__)), kernel=filehash(Path(__file__).with_name('detector_kernel.py')),
                external=external_sha, method=spec, length=widths, width=WIDTH, mixed_precision=False,
                lr=5e-5, epochs=5, batch=4, accumulation=1, warmup_steps=50, weight_decay=.01,
                updates_planned=expected_updates, criterion="first highest validation AUROC on prefix")
    seal = directory / "plan.json"
    if seal.exists():
        ensure(read(seal)==plan, "Detection protocol changed")
    else:
        save(seal, plan)
    print("verified inputs", name, seed, widths, flush=True)
    if check_only:
        return
    ensure(shutil.disk_usage(root).free > (60 << 30), "Disk reserve")
    ensure(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > (12 << 30), "Wait for GPU capacity")
    target = directory / 'verification.json'
    if target.exists():
        ensure(all(filehash(directory / file) == sha for file, sha in read(target)['files'].items()),
               'Complete trial changed')
        return
    args = SimpleNamespace(model=model_path, batch=4, accumulation=1, eval_batch=12, epochs=5, fp32=True,
                           warmup_steps=50, learning_rate=5e-5)
    job = dict(id=trial_id, seed=seed, fit=train, validation=val)
    device = 'cuda'
    model, history, best, weights = fit_detector(torch, transformers, tok, args, job, directory, WIDTH, device)
    ensure(history[-1]['successful_updates'] == expected_updates, "Incomplete detector training")
    val_scores, _ = evaluate(torch, model, tok, val, WIDTH, 12, device, False, False)
    cut = macro_threshold([r['label'] for r in val], val_scores)
    without = []
    for item in val:
        text = project(item["text"])
        without.append(dict(item, text=text, sha=hexdigest(text.encode())))
    tokenize(tok, without)
    files = {'plan.json':filehash(seal), 'learning-curve.json':filehash(directory/'learning-curve.json'),
             'best-state.pt':weights}
    for label, items in dict(validation=val, diagnostic_only=without, **other).items():
        data = predictor(torch, model, tok, items, cut, device)
        path = directory / (label + '.json')
        save(path, data)
        files[path.name] = filehash(path)
        v = data["predictions"]["whole"]
        print("score", name, seed, label, best["epoch"], round(v['auroc'],5), round(v['macro_f1'],5),
              v['tn_fp_fn_tp'], flush=True)
    ensure(all(filehash(directory / file) == sha for file,sha in files.items()), "Results changed")
    save(target, dict(files=files, trial=trial_id, best=best))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('arm')
    parser.add_argument("--seed", type=int, choices=MODEL_SEEDS, default=MODEL_SEEDS[0])
    parser.add_argument('--check-only',action='store_true')
    opt = parser.parse_args()
    os.umask(0o077)
    root = opt.root.resolve(strict=True)
    with lock(root / "checks/detector-transfer.lock"):
        trial(root, identifier(opt.arm), opt.seed, opt.check_only)


if __name__ == '__main__':
    main()
