"""Verify the frozen records and define a development panel on the research server."""
import argparse
import csv
from collections import Counter
import os
from pathlib import Path
import tarfile
import unicodedata
import zipfile

from generation.verify_v2 import verify
from pipeline.io import filehash, hexdigest, read, safe_parts, save, write_bytes
from pipeline.iteration import sources_from

PANEL = 'study60-continuation-v1'
PARENT = 'iter002-science400-v2'


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def put(path, data):
    if path.exists():
        ensure(path.is_file() and path.read_bytes() == data, f"Existing file differs: {path}")
    else:
        write_bytes(path, data)


def unpack(root, frozen, frozen_sha, inputs, input_sha):
    ensure(filehash(frozen) == frozen_sha and filehash(inputs) == input_sha, "Input integrity")
    vault = root / 'vault' / PARENT
    result = vault / 'result'
    seen = set()
    with tarfile.open(frozen, "r:gz") as archive:
        for member in archive:
            parts = safe_parts(member.name)
            ensure(member.isfile() and member.name not in seen and
                   (parts[0] == "result" or member.name in ("receipt.json", "archive-manifest.json")),
                   "Unexpected member")
            dest = vault.joinpath(*parts)
            ensure(dest.resolve().is_relative_to(vault.resolve()), "Unexpected destination")
            put(dest, archive.extractfile(member).read())
            seen.add(member.name)
    inventory = read(vault / "archive-manifest.json")
    receipt = read(vault / "receipt.json")
    ensure(receipt['run_id'] == inventory['run_id'] == PARENT, "Parent ID")
    ensure(receipt['boundary'] == 'verified_archive_ready', "Parent receipt")
    files = {f['path']: f for f in inventory["files"]}
    for name in sorted(seen):
        if name.startswith('result/'):
            record = files[name[7:]]
            dst = vault / name
            ensure(dst.stat().st_size == record['size'] and filehash(dst) == record['sha256'], name)
    manifest = read(result / "input/manifest.json")
    with zipfile.ZipFile(inputs) as zf:
        prefixes = [s[:-len('manifest.json')] for s in zf.namelist()
                    if Path(s).name == 'manifest.json']
        ensure(len(prefixes) == 1 and len(zf.namelist()) == len(set(zf.namelist())), "Input names")
        for doc in manifest["documents"]:
            name = doc["path"]
            data = zf.read(prefixes[0] + name)
            ensure(hexdigest(data) == doc['sha256'] == files['input/' + name]['sha256'], name)
            put((result / 'input').joinpath(*safe_parts(name)), data)
    check = verify(result)
    print("verified V2 full inputs and stage payloads", check, flush=True)
    return result, dict(frozen_material_sha256=frozen_sha, sources_sha256=input_sha,
                        original_archive_sha256=receipt['sha256'], **check)


def normalized(text):
    return hexdigest(' '.join(unicodedata.normalize("NFKC", text).casefold().split()).encode())


def select(result, size=6, panel=PANEL):
    manifest, docs = sources_from(result / "input")
    with (result / "tables/memberships.csv").open(encoding="utf-8-sig") as file:
        members = {d["source_id"]: d for d in csv.DictReader(file)}
    ensure(set(members) == {s["source_id"] for s in docs}, "Membership coverage")
    protected = [s for s in docs if s["is_test"] is not False]
    groups = {s["duplicate_group"] for s in protected}
    norms = {normalized(s["text"]) for s in protected}
    items, counts = [], Counter()

    def rank(doc):
        return hexdigest(("scidat-" + panel + "/" + doc["source_id"]).encode())

    for doc in sorted(docs, key=rank):
        m = members[doc['source_id']]
        ensure(m['source_sha256'] == doc['sha256'] and m['lang'] == doc['lang']
               and int(m['quintile']) == doc['quintile'], "Source identity")
        if m["status"] != "ok" or doc['is_test'] is not False:
            continue
        key = (doc['lang'], doc['quintile'])
        group, norm = doc['duplicate_group'], normalized(doc["text"])
        if counts[key] == size or group in groups or norm in norms:
            continue
        counts[key] += 1
        groups.add(group)
        norms.add(norm)
        items.append({k: v for k, v in doc.items() if k != 'text'})
    ensure(counts == {(lg, q): size for lg in ("ru", "en") for q in range(1, 6)}, "Quota")
    return dict(manifest, dataset_id=panel, count=len(items), documents=items,
                languages={"ru": 5 * size, "en": 5 * size},
                selection=dict(mode="frozen_v2_development", parent=PARENT,
                               rank="sha256(scidat-" + panel + "/ + source_id)",
                               quota_per_language_quintile=size, is_test=False,
                               membership_sha256=filehash(result / 'tables/memberships.csv'),
                               parent_manifest_sha256=filehash(result / 'input/manifest.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--inputs-sha", required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--frozen-sha", required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    ensure(not root.is_relative_to(Path(__file__).resolve().parents[1]), "Use a separate lab root")
    os.umask(0o077)
    result, info = unpack(root, args.frozen, args.frozen_sha, args.inputs, args.inputs_sha)
    panel = select(result)
    dataset = root / 'datasets' / PANEL
    for doc in panel['documents']:
        put(dataset / doc['path'], (result / 'input' / doc['path']).read_bytes())
    if (dataset / 'manifest.json').exists():
        ensure(read(dataset / 'manifest.json') == panel, "Panel already exists with different sources")
    else:
        save(dataset / 'manifest.json', panel)
    check, docs = sources_from(dataset)
    ensure(len(docs) == 60 and check == panel, "Panel integrity")
    info.update(dataset_id=PANEL, manifest_sha256=filehash(dataset / 'manifest.json'))
    save(root / "checks" / (PANEL + ".json"), info)
    print(PANEL, info['manifest_sha256'], check['languages'])


if __name__ == "__main__":
    main()
