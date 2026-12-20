"""Pinned encoder assets, full-document contextual blocks and deterministic test doubles."""
import gc
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from pipeline.profiling import enabled, span

ASSETS = json.loads(Path(__file__).with_name("models.json").read_text("utf-8"))
HF_CACHE = Path(__file__).resolve().parents[1] / ".runtime" / "huggingface" / "hub"


def model_directory(asset, *, offline, cache_dir=None):
    from huggingface_hub import hf_hub_download
    for name, expected in asset["files"].items():
        path = Path(hf_hub_download(asset["repository"], name, revision=asset["revision"],
                                    cache_dir=HF_CACHE if cache_dir is None else cache_dir,
                                    local_files_only=offline))
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Model asset checksum mismatch: {asset['repository']}/{name}")
        if name == "config.json":
            directory = path.parent
    return directory


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def blocks(n, capacity, margin):
    """(context_start, context_end, owned_start, owned_end) in native subwords."""
    if min(capacity, capacity - 2*margin) <= 0 or margin < 0:
        raise ValueError("Invalid encoder context or margin")
    if not n:
        return []
    if n <= capacity:
        return [(0, n, 0, n)]
    starts = list(range(0, n - capacity, capacity - 2*margin)) + [n-capacity]
    boundaries = [0] + [(a + capacity + b)//2 for a, b in zip(starts, starts[1:])] + [n]
    return [(a, a + capacity, b, c) for a, b, c in zip(starts, boundaries, boundaries[1:])]


def finish_gpu_work(device):
    # A blocking CPU copy already finishes the distance tiles. For model
    # forward passes one stream fence per batch attributes time to inference.
    if enabled() and device.startswith("cuda"):
        import torch
        torch.cuda.current_stream(device).synchronize()


class Synthetic:
    device = "cpu"

    def __init__(self, role, cfg):
        self.role = role
        self.capacity = cfg["context_length"] - 2
        self.cfg = cfg
        self.dimension = 12

    def tokenize(self, text):
        matches = list(re.finditer(r"\w+|[^\w\s]", text))
        ids = [int(sha256(m.group().encode())[:8], 16) for m in matches]
        return ids, [m.span() for m in matches]

    def parts(self, ids, spans):
        for a, b, start, end in spans:
            with span("measurement.encoder.batch", device=self.device, synthetic=True,
                      block_count=1, context_start=a, context_end=b):
                sub = np.asarray(ids[a:b], dtype=np.uint64) % 104729
                local = np.arange(len(sub))[:, None] + 1
                axis = np.arange(1, self.dimension + 1)[None, :]
                prev = np.r_[0, sub[:-1]][:, None]
                curr = sub[:, None]
                values = (np.sin((curr + 1) / (axis + 0.25) + local * 0.029)
                          + np.cos((curr + 1)*(prev + 1) / (axis * 107.0)))
            yield values[start-a:end-a].astype(np.float32)


class Live:
    def __init__(self, role, cfg):
        import torch
        from transformers import AutoModel, AutoTokenizer

        asset = ASSETS[role]
        with span("measurement.model.resolve_verify", repository=asset["repository"]):
            directory = model_directory(asset, offline=cfg["offline_models"],
                                        cache_dir=cfg.get("model_cache"))
        with span("measurement.model.tokenizer_load"):
            self.tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
        if not self.tok.is_fast:
            raise ValueError("A tokenizer with original Unicode offset mapping is required")
        self.device = cfg["device"]
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        with span("measurement.model.weights_load", device="cpu"):
            self.model = AutoModel.from_pretrained(directory, local_files_only=True, use_safetensors=True,
                                                   add_pooling_layer=False, torch_dtype=torch.float32)
        with span("measurement.model.to_device", device=self.device):
            self.model = self.model.to(self.device).eval()
            finish_gpu_work(self.device)
        self.dimension = self.model.config.hidden_size
        # Both pinned encoders use RoBERTa positional IDs with padding-relative offset.
        max_positions = self.model.config.max_position_embeddings - self.model.config.pad_token_id - 1
        limit = min(self.tok.model_max_length, max_positions)
        if cfg["context_length"] > limit:
            raise ValueError(f"Requested {cfg['context_length']} positions; model permits {limit}")
        # Read the single-sequence template from the pinned fast tokenizer. The
        # older build_inputs_with_special_tokens helper was removed in HF v5.
        probe = self.tok("template", add_special_tokens=True, return_special_tokens_mask=True)
        mask = probe["special_tokens_mask"]
        self.prefix = mask.index(0)
        stop = len(mask) - mask[::-1].index(0)
        if any(mask[self.prefix:stop]):
            raise ValueError("Pinned encoder requires contiguous content-token positions")
        self.leading_ids = probe["input_ids"][:self.prefix]
        self.trailing_ids = probe["input_ids"][stop:]
        self.capacity = cfg["context_length"] - len(self.leading_ids) - len(self.trailing_ids)
        self.cfg = cfg

    def tokenize(self, text):
        encoded = self.tok(text, add_special_tokens=False, truncation=False, padding=False,
                           return_offsets_mapping=True, verbose=False)
        return encoded["input_ids"], encoded["offset_mapping"]

    def parts(self, ids, spans):
        import torch
        size = self.cfg["encoder_batch_size"]
        with torch.inference_mode():
            for i in range(0, len(spans), size):
                batch = spans[i:i+size]
                with span("measurement.encoder.batch", device=self.device, block_count=len(batch),
                          batch_index=i // size, context_start=batch[0][0], context_end=batch[-1][1]):
                    with span("measurement.encoder.pack"):
                        sequences = [self.leading_ids + ids[a:b] + self.trailing_ids for a, b, _, _ in batch]
                        width = max(map(len, sequences))
                        padded = [row + [self.tok.pad_token_id]*(width-len(row)) for row in sequences]
                        # IDs equal to PAD may themselves occur as literal text.
                        mask = [[1]*len(row) + [0]*(width-len(row)) for row in sequences]
                    with span("measurement.encoder.input_transfer", padded_width=width):
                        token_ids = torch.tensor(padded, device=self.device)
                        attention = torch.tensor(mask, device=self.device)
                    with span("measurement.encoder.forward", padded_width=width):
                        hidden = self.model(input_ids=token_ids, attention_mask=attention).last_hidden_state
                        finish_gpu_work(self.device)
                    with span("measurement.encoder.output_transfer"):
                        parts = [hidden[j, self.prefix+start-a:self.prefix+end-a].cpu().numpy()
                                 for j, (a, _, start, end) in enumerate(batch)]
                # A timing scope must finish before yielding to the caller's CPU pooling.
                yield from parts


class StandardE5:
    """Run the pinned SentenceTransformer itself, including masked pooling and Normalize."""
    def __init__(self, cfg):
        import torch
        from importlib.metadata import version
        from sentence_transformers import SentenceTransformer

        if version("sentence-transformers") != "3.4.1":
            raise RuntimeError("The standard E5 profile requires sentence-transformers==3.4.1")
        directory = model_directory(ASSETS["text"], offline=cfg["offline_models"], cache_dir=cfg.get("model_cache"))
        self.device = cfg["device"]
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(str(directory), device=self.device, local_files_only=True,
                                         model_kwargs={"torch_dtype": torch.float32, "use_safetensors": True}).eval()
        self.tok = self.model.tokenizer
        if (self.model.max_seq_length != 512 or self.tok.truncation_side != "right"
                or self.model.default_prompt_name is not None or not self.model[1].pooling_mode_mean_tokens
                or self.model[2].__class__.__name__ != "Normalize"):
            raise ValueError("Unexpected tokenizer, pooling or normalization in pinned SentenceTransformer")

    def document(self, text):
        # Transformer.tokenize strips leading/trailing whitespace before calling its tokenizer.
        ids = self.tok(text.strip(), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        used = min(len(ids), 512 - self.tok.num_special_tokens_to_add(pair=False))
        value = self.model.encode(text, show_progress_bar=False, convert_to_numpy=True)
        if not np.isfinite(value).all():
            raise FloatingPointError("SentenceTransformer returned a nonfinite representation")
        return value, {"input_sha256": sha256(text.encode()), "n_tokens": len(ids), "tokens_covered": used,
                       "truncated_tokens": len(ids)-used, "device": self.device, "context_length": 512,
                       "pooling": "sentence_transformers_3.4.1_masked_mean_normalize",
                       "token_ids_sha256": sha256(np.asarray(ids, dtype="<u8").tobytes())}


@contextmanager
def encoder(role, cfg, synthetic):
    with span("measurement.model.load", model_role=role, requested_device=cfg["device"],
              synthetic=synthetic) as labels:
        if synthetic:
            instance = Synthetic(role, {**cfg, "context_length": 512} if role == "standard" else cfg)
        elif role == "standard":
            instance = StandardE5(cfg)
        else:
            instance = Live(role, cfg)
        labels["device"] = instance.device
    try:
        yield instance
    finally:
        with span("measurement.model.release", model_role=role, device=instance.device, synthetic=synthetic):
            if not synthetic:
                import torch
                del instance.model
                del instance.tok
                gc.collect()
                if instance.device.startswith("cuda"):
                    torch.cuda.empty_cache()


def encode(model, text, *, pool, prefix_only=False):
    with span("measurement.encoder.tokenize", characters=len(text)):
        ids, offsets = model.tokenize(text)
    size = min(len(ids), model.capacity) if prefix_only else len(ids)
    spans = blocks(size, model.capacity, model.cfg["context_margin"])
    provenance = {
        "n_tokens": len(ids), "tokens_covered": 0, "input_sha256": sha256(text.encode()),
        "token_ids_sha256": sha256(np.asarray(ids, dtype="<u8").tobytes()),
        "blocks": [list(s) for s in spans], "device": model.device, "truncated_tokens": len(ids)-size,
    }
    if pool:
        vector = np.zeros(model.dimension, dtype=np.float64)
    else:
        vector = np.empty((size, model.dimension), dtype=np.float32)
    cursor = 0
    for part, (a, b, start, end) in zip(model.parts(ids, spans), spans, strict=True):
        with span("measurement.encoder.pool" if pool else "measurement.encoder.collect",
                  owned_start=start, owned_end=end):
            if start != cursor or part.shape != (end-start, model.dimension):
                raise RuntimeError("Encoder produced a gap or duplicate in owned token positions")
            if not np.isfinite(part).all():
                raise FloatingPointError("Encoder returned non-finite hidden states")
            if pool:
                vector += part.sum(axis=0, dtype=np.float64)
            else:
                vector[start:end] = part
        cursor = end
    if cursor != size:
        raise RuntimeError("Incomplete subword coverage")
    provenance["tokens_covered"] = cursor
    if pool and cursor:
        vector /= cursor
    return vector, offsets, provenance


def document_embedding(model, text, mode):
    if mode == "standard" and isinstance(model, StandardE5):
        return model.document(text)
    value, _, meta = encode(model, text, pool=True, prefix_only=mode != "full")
    if mode == "standard":
        # Only the explicitly synthetic backend exercises this path.
        meta["pooling"] = "synthetic_prefix_with_two_special_positions"
        value = (value * meta["tokens_covered"] + 2.0) / (meta["tokens_covered"] + 2)
    else:
        meta["pooling"] = "mean_owned_content_fp64_l2"
    norm = np.linalg.norm(value)
    return value / norm if norm > 0 else value, meta
