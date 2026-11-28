"""Verified SaT inference and sentence boundaries in the original Unicode string."""
from contextlib import contextmanager
import gc
from importlib.metadata import version
from pathlib import Path

from pipeline.io import filehash, read
from pipeline.profiling import enabled, span

ASSETS = read(Path(__file__).with_name("sat-model.json"))
RUNTIME = Path(__file__).resolve().parents[1] / ".runtime" / "sbd"


def asset_dir(root, asset):
    return root / asset["repo"].split("/")[-1] / asset["revision"]


def verify_install(root=RUNTIME):
    for asset in ASSETS["assets"]:
        for name, expected in asset["files"].items():
            path = asset_dir(root, asset) / name
            if (not path.is_file() or path.stat().st_size != expected["bytes"]
                    or filehash(path) != expected["sha256"]):
                raise ValueError(f"SaT resource missing or corrupt: {path}. Run bash setup-server.sh")
    if version("wtpsplit") != ASSETS["wtpsplit"]:
        raise RuntimeError(f"Install wtpsplit=={ASSETS['wtpsplit']}")
    return ASSETS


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


@contextmanager
def segmenter(device, *, root=RUNTIME):
    import torch
    from wtpsplit import SaT

    model_spec, tokenizer_spec = verify_install(root)["assets"]
    model = SaT(str(asset_dir(root, model_spec)), tokenizer_name_or_path=str(asset_dir(root, tokenizer_spec)),
                from_pretrained_kwargs={"local_files_only": True, "torch_dtype": torch.float32})
    model.to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    if enabled():
        model.tokenizer = TimedTokenizer(model.tokenizer)

    def split(text):
        with torch.inference_mode():
            parts = list(model.split(text, **ASSETS["split"]))
            if device == "cuda":
                torch.cuda.synchronize()
        return parts

    try:
        yield split
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
