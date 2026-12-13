"""Pack the minimum archived V2 material for an owner-only transfer to JupyterHub."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import tarfile


def pack(root: Path, target: Path):
    original = root / "runs/iter002-science400-v2"
    source = original / "result"
    inventory = json.loads((original / "archive-manifest.json").read_bytes())
    wanted = [
        item for item in inventory["files"]
        if item["path"].startswith(("generation/documents/", "corpus/"))
        or item["path"] in {
            "cohort.json", "conditions.json", "input/manifest.json",
            "generation/snapshot.json", "tables/memberships.csv"
        }
    ]
    assert len(wanted) > 1900
    target.parent.mkdir(exist_ok=True, parents=True)
    with tarfile.open(target, "x:gz", compresslevel=5) as tf:
        for path in ["archive-manifest.json", "receipt.json"]:
            tf.add(original / path, arcname=path, recursive=False)
        for item in wanted:
            fn = source / item["path"]
            assert fn.is_file() and fn.resolve().is_relative_to(source.resolve())
            data = fn.read_bytes()
            assert len(data) == item["size"] and sha256(data).hexdigest() == item["sha256"]
            tf.add(fn, arcname="result/" + item["path"], recursive=False)
    print(len(wanted), target.stat().st_size, sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(".runtime/recovery13/v2-source-material.tgz"))
    args = parser.parse_args()
    vault = (args.root / ".runtime").resolve()
    if not args.out.resolve().is_relative_to(vault):
        parser.error("Use an owner-only path inside the ignored .runtime directory")
    pack(args.root, args.out)
