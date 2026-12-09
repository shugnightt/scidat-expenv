"""Install and verify the model and tokenizer used in the paired RU/EN pilot."""
import argparse
from pathlib import Path
import random

from pipeline.io import filehash, hexdigest, read, safe_parts, save
from . import shuffle
from .sat import DEFAULT_PROFILE, PROFILES, RUNTIME, assets_for, asset_dir, original_spans, runtime_identity, segmenter, verify_install


def download(root, profile=DEFAULT_PROFILE):
    from huggingface_hub import hf_hub_download

    for asset in assets_for(profile)["assets"]:
        directory = asset_dir(root, asset)
        for name, desc in asset["files"].items():
            path = directory / name
            if path.is_file() and path.stat().st_size == desc["bytes"] and filehash(path) == desc["sha256"]:
                continue
            hf_hub_download(asset["repo"], name, revision=asset["revision"], local_dir=directory,
                            token=False, force_download=path.exists())
    manifest = verify_install(root, profile)
    save(root / (profile + "-manifest.json"), manifest)


def smoke_test(split):
    for text in ("Первый опыт окончен. Второй опыт продолжается.",
                 "The first experiment is complete. The second one is in progress."):
        spans = original_spans(text, split(text))
        if len(spans) < 2 or shuffle(text, spans, 0, random.Random(42))[0] != text:
            raise ValueError(f"SaT failed the two-sentence identity check: {text!r}")


def verify_reference(split, corpus, review):
    """Repeat actual inference and permutation on every frozen pilot text."""
    corpus = corpus.resolve(strict=True)
    frozen = read(review / "sat-3l-sm-boundaries.json")
    if frozen["revision"] != assets_for("sat-3l-sm")["assets"][0]["revision"]:
        raise ValueError("The reference belongs to a different model revision")
    expected_shuffles = {(r["source_id"], r["origin"]): r for r in
                         read(review / "klshuffle-comparison.json")["documents"] if r["model"] == "sat-3l-sm"}
    seen = set()
    for row in frozen["documents"]:
        key = row["source_id"], row["origin"]
        path = corpus.joinpath(*safe_parts(row["path"])).resolve(strict=True)
        if not path.is_relative_to(corpus) or filehash(path) != row["text_sha256"]:
            raise ValueError(f"Reference text mismatch for {key}")
        text = path.read_bytes().decode("utf-8")
        bounds = original_spans(text, split(text))
        shuffled, _, order = shuffle(text, bounds, row["fraction"], random.Random(row["seed"]))
        digest = hexdigest(shuffled.encode()) if shuffled is not None else None
        reference = expected_shuffles[key]
        if (key in seen or bounds != row["bounds"] or order != reference["sentence_order"]
                or digest != reference["shuffled_sha256"] or row["text_sha256"] != reference["text_sha256"]):
            raise ValueError(f"Segmentation or permutation differs for {key}")
        seen.add(key)
    if not seen or seen != set(expected_shuffles):
        raise ValueError("Incomplete reference coverage")
    return len(seen)


def main():
    commands = argparse.ArgumentParser(description=__doc__)
    commands.add_argument("--model", choices=PROFILES, default=DEFAULT_PROFILE)
    commands.add_argument("--download", action="store_true", help="Fetch any missing or changed pinned files")
    commands.add_argument("--smoke-test", action="store_true", help="Run offline RU and EN segmentation")
    commands.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    commands.add_argument("--reference", type=Path, help="Directory containing the pilot server review")
    commands.add_argument("--corpus", type=Path, help="Pilot result directory with the original text bytes")
    args = commands.parse_args()
    if (args.reference is None) != (args.corpus is None):
        commands.error("--reference and --corpus must be supplied together")
    if args.download:
        download(RUNTIME, args.model)
    elif not (args.smoke_test or args.reference):
        verify_install(RUNTIME, args.model)
    if args.smoke_test or args.reference:
        device = runtime_identity(args.device)["device"]
        if args.reference and args.model != "sat-3l-sm":
            commands.error("The frozen 3L reference requires --model sat-3l-sm")
        with segmenter(device, profile=args.model) as split:
            if args.smoke_test:
                smoke_test(split)
                print(f"RU/EN SaT cold inference OK ({device})")
            if args.reference:
                print("Frozen documents verified:", verify_reference(split, args.corpus, args.reference))
    print("Verified SaT model and tokenizer:", *(asset["revision"] for asset in assets_for(args.model)["assets"]))


if __name__ == "__main__":
    main()
