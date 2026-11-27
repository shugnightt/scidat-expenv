"""Fetch pinned resources without constructing a model or requiring a GPU."""
from pathlib import Path
from huggingface_hub import hf_hub_download

from pipeline.io import filehash
from .encoders import ASSETS


def main():
    for spec in ASSETS.values():
        for name, sha in spec["files"].items():
            path = Path(hf_hub_download(spec["repository"], name, revision=spec["revision"]))
            if filehash(path) != sha:
                raise ValueError(f"Расхождение SHA-256: {spec['repository']} {name}")
        print(spec["repository"], spec["revision"])


if __name__ == "__main__":
    main()
