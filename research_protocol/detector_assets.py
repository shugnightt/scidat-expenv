"""Pin Microsoft model bytes to the model passport used in the original SciDat experiments."""
from pathlib import Path
from importlib.metadata import version
import os
import shutil
import sys

from pipeline.io import filehash, lock, read, save


def verified(root):
    spec = read(Path(__file__).with_name("detector_model.json"))
    path = root / 'models' / spec['repository']
    for name in ('torch', 'transformers'):
        if version(name) != spec[name]:
            raise ValueError(f"{name} differs from detector protocol")
    for name, digest in spec["files"].items():
        if filehash(path / name) != digest:
            raise ValueError("Detector weights or tokenizer do not match the passport")
    return path, spec


def fetch(root):
    from huggingface_hub import hf_hub_download
    spec = read(Path(__file__).with_name("detector_model.json"))
    path = root / 'models' / spec['repository']
    if shutil.disk_usage(root).free < (60 << 30):
        raise RuntimeError("Insufficient research workspace reserve")
    with lock(root / "checks/detector-assets.lock"):
        for name, digest in spec["files"].items():
            item = path / name
            if not item.is_file():
                hf_hub_download(spec["repository"], filename=name, token=False, local_dir=path,
                                etag_timeout=65)
            if filehash(item) != digest:
                raise ValueError("Unexpected upstream change in " + name)
            print("verified", name, digest, flush=True)
        verified(root)
        save(root / "checks/detector-assets.json", spec)


if __name__ == "__main__":
    os.umask(0o077)
    fetch(Path(sys.argv[1]).resolve(strict=True))
