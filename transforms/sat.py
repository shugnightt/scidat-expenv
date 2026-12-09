"""Verified SaT inference and sentence boundaries in the original Unicode string."""
from contextlib import contextmanager
import gc
from importlib.metadata import version
from pathlib import Path

from pipeline.io import filehash, read
from pipeline.profiling import enabled, span

ASSETS = read(Path(__file__).with_name("sat-model.json"))
HISTORICAL = read(Path(__file__).with_name("sat-model-3l.json"))
DEFAULT_PROFILE = "sat-12l-sm"
PROFILES = (DEFAULT_PROFILE, "sat-3l-sm")
RUNTIME = Path(__file__).resolve().parents[1] / ".runtime" / "sbd"


def assets_for(profile=DEFAULT_PROFILE):
    if profile not in PROFILES:
        raise ValueError(f"Unknown SaT profile: {profile!r}")
    return ASSETS if profile == DEFAULT_PROFILE else HISTORICAL


def asset_dir(root, asset):
    return root / asset["repo"].split("/")[-1] / asset["revision"]


def verify_install(root=RUNTIME, profile=DEFAULT_PROFILE):
    spec = assets_for(profile)
    for asset in spec["assets"]:
        for name, expected in asset["files"].items():
            path = asset_dir(root, asset) / name
            if (not path.is_file() or path.stat().st_size != expected["bytes"]
                    or filehash(path) != expected["sha256"]):
                raise ValueError(f"SaT resource missing or corrupt: {path}. Run bash setup-server.sh")
    if version("wtpsplit") != spec["wtpsplit"]:
        raise RuntimeError(f"Install wtpsplit=={spec['wtpsplit']}")
    return spec


def original_spans(text, parts):
    """Account for every code point; whitespace between sentences stays in its slot."""
    spans = []
    offset = 0
    for part in parts:
        if not text.startswith(part, offset):
            raise ValueError("SaT changed source characters")
        end = offset + len(part)
        if part.strip():
            spans.append([offset + len(part) - len(part.lstrip()), end - (len(part) - len(part.rstrip()))])
        offset = end
    if offset != len(text):
        raise ValueError("SaT dropped the end of a document")
    return spans


class TimedTokenizer:
    """Profile the actual tokenizer call made by wtpsplit without a second tokenization."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, *args, **kwargs):
        with span("transforms.sbd_tokenize"):
            return self.tokenizer(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)


def runtime_identity(requested):
    import torch
    device = requested
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("SaT requires CUDA for the selected device profile")
    return {"device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "packages": {name: version(name) for name in
                         ("wtpsplit", "transformers", "tokenizers", "numpy", "nltk", "ruwordnet", "sqlalchemy")}}


def confirmed_ends(text, probabilities, threshold):
    """Map predictions to content ends. The trailing residual in split() has no vote."""
    import numpy as np
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(text),) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid character-aligned SaT predictions")
    ends = []
    for index in np.flatnonzero(probabilities > threshold):
        end = int(index) + 1
        while end and text[end - 1].isspace():
            end -= 1
        if end and (not ends or end != ends[-1]):
            ends.append(end)
    return ends


@contextmanager
def segmenter(device, *, root=RUNTIME, profile=DEFAULT_PROFILE):
    import torch
    from wtpsplit import SaT

    spec = verify_install(root, profile)
    model_spec, tokenizer_spec = spec["assets"]
    model = SaT(str(asset_dir(root, model_spec)), tokenizer_name_or_path=str(asset_dir(root, tokenizer_spec)),
                from_pretrained_kwargs={"local_files_only": True, "torch_dtype": torch.float32})
    model.to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    if enabled():
        model.tokenizer = TimedTokenizer(model.tokenizer)

    def split(text):
        with torch.inference_mode():
            parts = list(model.split(text, **spec["split"]))
            if device == "cuda":
                torch.cuda.synchronize()
        return parts

    def predicted_ends(text):
        with torch.inference_mode():
            probs = model.predict_proba(text, stride=64)
        return confirmed_ends(text, probs, spec["split"]["threshold"])

    split.confirmed_ends = predicted_ends

    try:
        yield split
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
