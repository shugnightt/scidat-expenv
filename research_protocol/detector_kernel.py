"""Training and inference kernels from the archived SciDat mDeBERTa implementation.

The original trainer digest is pinned in detector_model.json. The extracted functions
preserve the optimizer, pooling, early checkpoint selection and tie-breaking rules.
Only the counter for successfully scheduled updates and an FP32 check are added.
"""
import math

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline.io import filehash, save as write


def encode_batch(tokenizer, pieces, device):
    windows = [tokenizer.build_inputs_with_special_tokens(chunk) for chunk in pieces]
    return tokenizer.pad({"input_ids": windows}, padding=True, return_tensors="pt").to(device)


def logits_pass(torch, model, tokenizer, rows, width, batch, device, compare_full, fp16):
    pieces, parents, sizes = [], [], []
    for n, row in enumerate(rows):
        token_ids = row["tokens"]
        length = len(token_ids) if compare_full else min(width, len(token_ids))
        for lo in range(0, length, width):
            chunk = token_ids[lo:lo + width]
            pieces.append(chunk)
            parents.append(n)
            sizes.append(len(chunk))
    scores = []
    with torch.inference_mode():
        for lo in range(0, len(pieces), batch):
            inputs = encode_batch(tokenizer, pieces[lo:lo + batch], device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                out = model(**inputs).logits.float()
            if not torch.isfinite(out).all():
                out = model(**inputs).logits.float()
            if not torch.isfinite(out).all():
                raise FloatingPointError("Nonfinite detector logits")
            scores.extend((out[:, 1] - out[:, 0]).cpu().tolist())
    return np.asarray(scores), np.asarray(parents), np.asarray(sizes)


def evaluate(torch, model, tokenizer, rows, width, batch, device, compare_full, fp16):
    vals, parents, sizes = logits_pass(torch, model, tokenizer, rows, width, batch, device, compare_full, fp16)
    first = vals[np.r_[True, parents[1:] != parents[:-1]]]
    if not compare_full:
        return first, first
    weighted = np.bincount(parents, weights=vals * sizes, minlength=len(rows))
    return first, weighted / np.bincount(parents, weights=sizes, minlength=len(rows))


def macro_f1(y, prediction):
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    tp = np.count_nonzero(y & pred)
    fp = np.count_nonzero(~y & pred)
    tn = np.count_nonzero(~y & ~pred)
    fn = np.count_nonzero(y & ~pred)
    return 0.5 * (2 * tp / max(1, 2 * tp + fp + fn) + 2 * tn / max(1, 2 * tn + fp + fn))


def macro_threshold(y, scores):
    cuts = [0.0, *np.unique(scores).tolist(), math.nextafter(float(max(scores)), math.inf)]
    return float(max(cuts, key=lambda t: (macro_f1(y, scores >= t), -abs(t), -t)))


def fit_detector(torch, transformers, tokenizer, args, job, directory, width, device):
    transformers.set_seed(job["seed"] % (2 ** 32))
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        str(args.model), num_labels=2, local_files_only=True).to(device)
    labels_val = np.asarray([r["label"] for r in job["validation"]], dtype=int)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    updates_per_epoch = math.ceil(math.ceil(len(job["fit"]) / args.batch) / args.accumulation)
    updates = updates_per_epoch * args.epochs
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=min(args.warmup_steps, updates - 1), num_training_steps=updates)
    scaler = torch.amp.GradScaler("cuda", enabled=not args.fp32)
    rng = np.random.default_rng(job["seed"])
    checkpoint = directory / "best-state.pt"
    completed = 0
    history = []
    best = None
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(job["fit"])).tolist()
        blocks = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for i, block in enumerate(blocks):
            rows = [job["fit"][j] for j in block]
            inputs = encode_batch(tokenizer, [r["tokens"][:width] for r in rows], device)
            y = torch.tensor([r["label"] for r in rows], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=not args.fp32):
                logits = model(**inputs).logits.float()
                loss = torch.nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            divisor = min(args.accumulation, len(blocks) - i // args.accumulation * args.accumulation)
            scaler.scale(loss / divisor).backward()
            total_loss += float(loss.detach()) * len(rows)
            if (i + 1) % args.accumulation == 0 or i + 1 == len(blocks):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=args.fp32)
                prior_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= prior_scale:
                    scheduler.step()
                    completed += 1
        model.eval()
        observed, _ = evaluate(torch, model, tokenizer, job["validation"], width, args.eval_batch,
                               device, False, not args.fp32)
        metric = float(roc_auc_score(labels_val, observed))
        info = {"epoch": epoch + 1, "validation_auc_first": metric, "mean_fit_loss": total_loss / len(order)}
        info["successful_updates"] = completed
        history.append(info)
        print(f"FIT_EPOCH {job['id']} {info}", flush=True)
        if best is None or metric > best["validation_auc_first"]:
            best = info
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
        write(directory / "learning-curve.json", history)
    if args.fp32 and completed != updates:
        raise ValueError("Missing optimization steps")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    del state
    model.eval()
    return model, history, best, filehash(checkpoint)
