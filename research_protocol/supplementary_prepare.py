"""Freeze auxiliary samples only. No model calls, no official test registration."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import tempfile

from pipeline.io import canonical, filehash, hexdigest, lock, read, save, write_bytes
from research_reproduction import experiment, sampling
if __package__:
    from . import supplementary_sources as source
else:  # standalone scripts with the frozen measurement checkout on PYTHONPATH
    import supplementary_sources as source


SCOPE = "supplementary-17-v1"
SEEDS = (42, 20261213)
SPLITS = dict(ghostbuster="unspecified", mgtbench="unspecified", m4="unspecified",
              pan24="bootstrap", dagpap22="train")
RELEASES = {
    "ghostbuster": ("https://github.com/vivek3141/ghostbuster-data",
                    "86ebd72590556a81622986fab736ab9227a948af"),
    "mgtbench": ("https://drive.google.com/drive/folders/1p4iBeM4r-sUKe8TnS4DcYlxvQagcmola",
                 "three wide CSVs, content hashes in source_files"),
    "m4": ("https://github.com/mbzuai-nlp/M4", "628bf0fcb2e8c6b7ffa71fd1af6be413aced8f7d"),
    "pan24": ("https://zenodo.org/records/10718757", "10718757"),
    "dagpap22": ("https://www.kaggle.com/competitions/detecting-generated-scientific-papers",
                 "train.csv only, fake is a mixed class"),
}


def digest(obj):
    return hexdigest(canonical(obj))


def pan_groups(rows, seed, size, audit):
    """One human and one machine per news source. Model quotas differ by at most one."""
    groups = defaultdict(dict)
    labels = defaultdict(set)
    models = set()
    for r in rows:
        k = r["source_group_id"]
        model = r["generator"] if r["label"] == "machine" else "human"
        if model in groups[k]:
            raise ValueError("Repeated PAN source/model")
        if r["label"] == "machine":
            models.add(model)
        labels[hexdigest(r["text"].encode())].add(r["label"])
        groups[k][model] = r
    if len(groups) != 1087 or len(models) != 13 or any(set(g) != models | {"human"} for g in groups.values()):
        raise ValueError("Expected complete PAN24 bootstrap release")
    order = sorted(groups, key=lambda x: digest([seed, "pan24", "source", x]))
    cycle = sorted(models, key=lambda x: digest([seed, "pan24", "model", x]))
    used, out = set(), []
    skipped_empty = 0
    for group in order:
        model = cycle[(len(out) // 2) % len(cycle)]
        pair = [groups[group][k] for k in ("human", model)]
        if any(not r["text"].strip() for r in pair):
            skipped_empty += 1
            continue
        hashes = {hexdigest(r["text"].encode()) for r in pair}
        if len(hashes) != 2 or hashes & used or any(len(labels[h]) != 1 for h in hashes):
            continue
        out.extend(pair)
        used.update(hashes)
        if len(out) == 2 * size:
            break
    if len(out) != 2 * size:
        raise ValueError("Insufficient distinct PAN24 groups")
    audit.update(source_groups=len(groups), selected_groups=size, model_cycle=cycle,
                 skipped_empty_at_draw=skipped_empty)
    return out


def draw(slug, root, cfg, work):
    audit = {}
    rows = source.records(slug, root, audit=audit, retain_pan_slots=slug == "pan24")
    if slug == "pan24":
        rows = pan_groups(rows, cfg["selection_seed"], cfg["per_class"], audit)
    chosen, stats, issues = sampling.select(rows, slug, dict(cfg, seed=cfg["selection_seed"]), work)
    if issues or len(chosen) != 2 * cfg["per_class"] or stats["selection_scope"] != "full_monolingual":
        raise ValueError(f"{slug} incomplete: {issues}")
    if slug == "dagpap22" and sum(audit[k] for k in sampling.LABELS) != 5327:
        raise ValueError("Expected the complete labelled competition train")
    if len({r["text_sha256"] for r in chosen}) != len(chosen):
        raise ValueError("Duplicate selected text")
    if any(r["split"] != SPLITS[slug] or r["language"] != "en" or not r["source_group_id"] for r in chosen):
        raise ValueError("Unexpected split, language or missing source identity")
    groups = {c: Counter(r["source_group_id"] for r in chosen if r["label"] == c) for c in sampling.LABELS}
    stats["group_counts"] = {c: len(g) for c, g in groups.items()}
    stats["max_documents_per_group"] = {c: max(g.values()) for c, g in groups.items()}
    stats["shared_groups"] = len(groups["human"].keys() & groups["machine"].keys())
    stats["eligible_in_split"] = stats.pop("eligible_test")
    stats["split_languages"] = stats.pop("test_languages")
    stats["selection_scope"] = SCOPE
    stats["reader_audit"] = audit
    stats["source"]["complete_corpus"] = False
    stats["source_scope"] = ("500 исходных новостей и по одной генерации на каждую"
                             if slug == "pan24" else "Дополнительная англоязычная выборка")
    return chosen, stats


def freeze(root, reference, slug, seed):
    ref = experiment.checked_config(reference)
    if (slug not in SPLITS or seed not in SEEDS or ref["schema"] != 2 or ref["backend"] != "live"
            or ref["mode"] != "research" or ref["selection"] != "official-ru-en-v2"
            or ref["split"] != "test" or ref["per_class"] != 500
            or not ref["seed"] == ref["measurement"]["seed"] == ref["transforms"]["seed"] == 42):
        raise ValueError("Wrong deployment or reference configuration")
    variant = "pan24-nonempty-v2" if slug == "pan24" else slug
    cfg = dict(ref, datasets=[slug], selection_seed=seed, split=SPLITS[slug],
               protocol_id=f"{SCOPE}-{variant}-{seed}")
    folder = root / "sources" / slug
    before = sampling.inventory(folder)
    if not before or folder.is_symlink() or any(p.is_symlink() for p in folder.rglob("*")):
        raise ValueError("Missing or linked supplementary source")
    hashes = {name: filehash(folder / name) for name in before}
    code = dict(experiment.code_identity(), config_sha256=digest(cfg))
    target = root / "runs" / cfg["protocol_id"]
    scripts = {p.name: filehash(p) for p in (Path(__file__), Path(source.__file__))}
    seal = dict(config_sha256=code["config_sha256"], code_sha256=code["sha256"],
                reference_config_sha256=digest(ref), source_sha256=digest(hashes), adapters=scripts)
    with lock(root / (target.name + ".lock")):
        if target.exists():
            m = sampling.checked_manifest(target / "datasets" / slug)
            if (read(target / "freeze.json") != dict(seal, manifest_sha256=m["manifest_sha256"])
                    or experiment.checked_config(target) != cfg or m["source_files"] != hashes):
                raise ValueError("Existing registration differs, use a new ID")
            experiment.verify_code(target)
            return m
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "prepared"
            dest = stage / "datasets" / slug
            dest.mkdir(parents=True)
            chosen, stats = draw(slug, folder, cfg, dest)
            if before != sampling.inventory(folder):
                raise ValueError("Source changed during preparation")
            url, revision = RELEASES[slug]
            metadata = dict(source_url=url, revision=revision, complete_corpus=False,
                            scope=stats["source_scope"], eligible_for_official_thresholds=False)
            write_bytes(dest / "sample.jsonl", b"".join(canonical(r) + b"\n" for r in chosen))
            m = dict(dataset=slug, source=metadata, source_files=hashes, source_sha256=digest(hashes),
                     sample_sha256=filehash(dest / "sample.jsonl"), seed=seed, per_class=500,
                     split=cfg["split"], selection=cfg["selection"], statistics=stats,
                     issues=[], status="prepared",
                     documents=[{k: v for k, v in r.items() if k != "text"} for r in chosen])
            m["manifest_sha256"] = digest(m)
            save(dest / "manifest.json", m)
            save(dest / "prepare-status.json", dict(status="prepared", issues=[], selection_scope=SCOPE))
            save(stage / "config.json", cfg)
            save(stage / "code.json", code)
            save(stage / "freeze.json", dict(seal, manifest_sha256=m["manifest_sha256"]))
            sampling.checked_manifest(dest)
            stage.rename(target)
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("slug", choices=sorted(SPLITS))
    args = parser.parse_args()
    os.umask(0o077)
    panels = []
    for seed in SEEDS:
        m = freeze(args.root, args.reference, args.slug, seed)
        panels.append(m)
        print(args.slug, seed, m["manifest_sha256"], m["statistics"]["group_counts"], flush=True)
    if panels[0]["source_sha256"] != panels[1]["source_sha256"]:
        raise ValueError("Source drift between draws")
    for label in sampling.LABELS:
        sets = [{d["text_sha256"] for d in m["documents"] if d["label"] == label} for m in panels]
        print(args.slug, label, "overlap", len(sets[0] & sets[1]))


if __name__ == "__main__":
    main()
