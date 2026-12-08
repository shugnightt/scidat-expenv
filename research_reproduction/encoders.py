"""Pinned feature extraction shared by the independent dataset metrics."""

import json
import platform
import sys
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from measurement import encoders as shared


_DEFAULTS = json.loads(Path(shared.__file__).with_name("defaults.json").read_text("utf-8"))
_OPTIONS = ("device", "offline_models", "context_length", "context_margin", "encoder_batch_size")
_DEPENDENCIES = (
    "torch", "numpy", "scipy", "transformers", "tokenizers", "huggingface-hub",
    "safetensors", "sentencepiece", "matplotlib", "nltk", "ruwordnet", "SQLAlchemy",
    "wtpsplit", "scikit-learn", "protobuf", "regex", "pandas", "jieba", "Janome",
)


def _settings(options):
    settings = {key: _DEFAULTS[key] for key in _OPTIONS}
    if options:
        unknown = set(options) - set(_OPTIONS) - {"model_cache"}
        if unknown:
            raise ValueError(f"Unknown encoder options: {sorted(unknown)}")
        settings.update(options)
    if not isinstance(settings["offline_models"], bool):
        raise ValueError("offline_models requires a boolean")
    for key in ("context_length", "context_margin", "encoder_batch_size"):
        if type(settings[key]) is not int:
            raise ValueError(f"{key} requires an integer")
    if not 3 <= settings["context_length"] <= 512:
        raise ValueError("context_length must be in [3, 512]")
    if not 0 <= 2 * settings["context_margin"] < settings["context_length"] - 2:
        raise ValueError("Invalid overlap for the requested contextual block")
    if settings["encoder_batch_size"] < 1:
        raise ValueError("encoder_batch_size must be positive")
    return settings


def _existing_cache(role):
    # A server provisioned by SciDat has a project-local cache. A preprovisioned
    # workstation may store exactly the same pinned revision in HF_HUB_CACHE.
    from huggingface_hub.constants import HF_HUB_CACHE

    asset = shared.ASSETS[role]
    repo_dir = "models--" + asset["repository"].replace("/", "--")
    for cache in (shared.HF_CACHE, Path(HF_HUB_CACHE)):
        snapshot = cache / repo_dir / "snapshots" / asset["revision"]
        if all((snapshot / name).is_file() for name in asset["files"]):
            return cache
    return shared.HF_CACHE


def encoder_manifest(options=None, *, synthetic=False):
    """Return JSON-safe scientific settings, asset identities and execution versions."""
    settings = _settings(options)
    deps = {}
    for name in _DEPENDENCIES:
        try:
            deps[name] = version(name)
        except PackageNotFoundError:
            deps[name] = None
    execution = {
        "python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(),
        "packages": deps,
    }
    if not synthetic:
        import torch

        device = settings["device"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        execution.update({
            "device": str(device), "torch_build": torch.__version__,
            "cuda_toolkit": torch.version.cuda, "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_precision": torch.get_float32_matmul_precision(),
        })
        if device.type == "cuda":
            execution.update({
                "gpu": torch.cuda.get_device_name(device),
                "compute_capability": list(torch.cuda.get_device_capability(device)),
                "cudnn": torch.backends.cudnn.version(),
            })
    return {
        "backend": "synthetic-fixture" if synthetic else "huggingface-pytorch",
        "assets": None if synthetic else shared.ASSETS,
        "settings": {key: settings[key] for key in _OPTIONS},
        "policy": {
            "layer": "last_hidden_state", "forward_dtype": "float32",
            "long_documents": "overlap_blocks_each_native_subword_owned_once",
            "special_tokens": "context_only_excluded_from_points_and_mean",
            "e5_prefix": "", "e5_pool": "arithmetic_mean_of_owned_native_subwords_float64",
        },
        "execution": execution,
    }


class _Representation:
    def __init__(self, role, model, synthetic):
        self.role = role
        self.model = model
        self.synthetic = synthetic

    def _encode(self, text, *, pool):
        if not isinstance(text, str):
            raise TypeError("Expected the original Unicode document")
        vector, _, coverage = shared.encode(self.model, text, pool=pool)
        coverage.update({
            "model_role": self.role, "synthetic": self.synthetic,
            "revision": None if self.synthetic else shared.ASSETS[self.role]["revision"],
        })
        return vector, coverage

    def tokens(self, text):
        if self.role != "token":
            raise ValueError("Token topology requires the RoBERTa encoder")
        return self._encode(text, pool=False)

    def document(self, text):
        if self.role != "text":
            raise ValueError("Document shifts require the E5 encoder")
        vector, coverage = self._encode(text, pool=True)
        if not coverage["tokens_covered"] or not np.isfinite(vector).all() or not np.any(vector):
            raise ValueError("Document embedding undefined: empty or zero representation")
        return vector, coverage


@contextmanager
def open_encoder(role, options=None, *, synthetic=False):
    """Load and verify one model per stage. Synthetic output is explicitly marked."""
    if role not in shared.ASSETS:
        raise ValueError(f"Unknown encoder role: {role}")
    settings = _settings(options)
    if not synthetic and not settings.get("model_cache"):
        settings["model_cache"] = _existing_cache(role)
    with shared.encoder(role, settings, synthetic) as model:
        yield _Representation(role, model, synthetic)
