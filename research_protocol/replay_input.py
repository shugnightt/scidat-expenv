"""Fresh 40+40 development assignments, excluding all three earlier intakes."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import zipfile

from pipeline.io import canonical, filehash, hexdigest, lock, read
from . import fresh_input as fresh


PANEL = "fresh80-development-v1"
REPLAY = fresh.Intake(
    "fresh80-20261216-v1", 2026121601, ((PANEL, 8, 1),),
    fresh.EXEMPLARS.prior + ((fresh.EXEMPLARS.name, tuple(k for k, _, _ in fresh.EXEMPLARS.parts)),),
)
ARCHIVE = REPLAY.name + ".zip"


def allocation(documents):
    """Rebuild the assignment and check lengths independently of the supplied strata."""
    panels, roles = fresh.partition(documents, REPLAY)
    for lang in REPLAY.expected:
        rows = sorted((d for d in documents if d["lang"] == lang),
                      key=lambda d: (d["chars"], d["source_id"]))
        for i, d in enumerate(rows):
            fresh.check(type(d["quintile"]) is int and d["quintile"] == 1 + i // 8,
                        "Unexpected length stratum")
    counts = Counter((r["lang"], r["quintile"], r["role"]) for r in roles.values())
    fresh.check(counts == {(lg, q, role): count for lg in REPLAY.expected for q in range(1, 6)
                           for role, count in (("train", 6), ("validation", 1), ("internal_test", 1))},
                "Unexpected allocation")
    return panels[PANEL], roles


def inspect_package(archive):
    with zipfile.ZipFile(archive) as z:
        fresh.check(len(z.infolist()) == 83 and sum(i.file_size for i in z.infolist()) < 2**30,
                    "Unexpected package inventory")
        manifest = json.loads(z.read(REPLAY.name + "/manifest.json"))
    spec = manifest["selection"]
    fresh.check(manifest["dataset_id"] == REPLAY.name and manifest["languages"] == REPLAY.expected
                and manifest["count"] == spec["requested_count"] == 80
                and spec["seed"] == REPLAY.seed and spec["mode"] == "fresh_group_v1"
                and spec["reserved_test_split_excluded"] is True and spec["imrad_only"] is False
                and spec["pack_code"] == fresh.code_hash(), "Unexpected replay design")
    allocation(manifest["documents"])
    return spec


def pack(root, dest):
    # Keep the historical multiset, including repeated identical manifests.
    root, dest = root.resolve(strict=True), dest.resolve()
    fresh.check(dest.name == ARCHIVE and dest.is_relative_to(root / ".runtime"),
                "Use the registered private destination")
    with lock(root / ".runtime" / (REPLAY.name + ".lock")):
        fresh.check(not dest.exists(), "Use a fresh private destination")
        previous = root / ".runtime/day15" / (fresh.EXEMPLARS.name + ".zip")
        with zipfile.ZipFile(previous) as z:
            data = z.read(fresh.EXEMPLARS.name + "/manifest.json")
        prior = json.loads(data)
        expected = sorted([*prior["selection"]["history"], hexdigest(data)])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            target = Path(tmp) / ARCHIVE
            fresh.pack(root, target, REPLAY)
            spec = inspect_package(target)
            fresh.check(spec["history"] == expected
                        and spec["historical_groups"] == prior["selection"]["historical_groups"] + prior["count"]
                        and spec["protected_groups"] == prior["selection"]["protected_groups"],
                        "Earlier allocation or protected pool changed")
            target.rename(dest)


def verify(root):
    """Reopen all 80 texts and return only the reproducible roles bound to this release."""
    from pipeline.iteration import sources_from

    root = Path(root)
    panel = root / "datasets" / PANEL
    manifest, sources = sources_from(panel)
    ordered, roles = allocation(manifest["documents"])
    receipt = read(root / "checks" / (REPLAY.name + ".json"))
    meta = read(root / "checks" / (PANEL + ".json"))
    expected = dict(mode="fresh_partition_v1", parent=REPLAY.name,
                    manifest_sha256=receipt["panel_sha256"], reserved_test_split_excluded=True,
                    protocol=fresh.code_hash())
    fresh.check(manifest["dataset_id"] == PANEL and manifest["selection"] == expected
                and ordered == manifest["documents"] and len(sources) == 80
                and receipt["code"] == fresh.code_hash() and receipt["roles"] == roles
                and receipt["panels"] == {PANEL: meta}
                and meta == dict(manifest_sha256=filehash(panel / "manifest.json"), n=80,
                                 languages=REPLAY.expected, package_sha256=receipt["package_sha256"],
                                 roles_sha256=hexdigest(canonical(roles))), "Replay receipt mismatch")
    hashes = {r["h"] for r in roles.values()}
    for name, panels in REPLAY.prior:
        prior = read(root / "checks" / (name + ".json"))
        fresh.check(set(prior["panels"]) == set(panels)
                    and roles.keys().isdisjoint(prior["roles"])
                    and hashes.isdisjoint(r["h"] for r in prior["roles"].values()),
                    "Overlap with prior intake")
        for key in panels:
            fresh.check(receipt["parents"][key] == prior["panels"][key]["manifest_sha256"]
                        == filehash(root / "datasets" / key / "manifest.json"), "Prior manifest changed")
    return roles


def admit(root, archive, sha):
    fresh.check(archive.name == ARCHIVE and sha and filehash(archive) == sha, "Transport mismatch")
    with lock(root / "checks" / (REPLAY.name + ".lock")):
        inspect_package(archive)
        # The shared importer checks every prior seal, all payloads and server history before writing.
        fresh.admit(root, archive, sha, REPLAY)
        roles = verify(root)
        print("verified replay", PANEL, len(roles), hexdigest(canonical(roles)), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "admit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args(argv)
    root = args.root.resolve(strict=True)
    archive = args.archive.resolve()
    os.umask(0o077)
    if args.mode == "pack":
        fresh.check(args.sha256 is None, "Transport digest is for admission only")
        pack(root, archive)
    else:
        admit(root, archive, args.sha256)


if __name__ == "__main__":
    main()
