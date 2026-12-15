"""Prepare a private input package, then partition it without looking at outcomes.

Only the pack operation runs beside the private selection and preprocessing
modules. It reads no model responses or scientific measurements. The admit
operation runs on the server and needs only the public code and the package.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import argparse
import json
import os
from pathlib import Path
import tempfile
import unicodedata
import zipfile

from pipeline.io import canonical, filehash, hexdigest, lock, read, safe_parts

PACKAGE = "fresh600-20261215-v1"
PANELS = ("fresh120-discovery-v1", "fresh480-confirmation-v1")
SEED = 2026121501
EXPECTED = {"ru": 300, "en": 300}


@dataclass(frozen=True)
class Intake:
    name: str
    seed: int
    # (panel ID, assignments per language and length block, size of each held-out split)
    parts: tuple
    # (prior package, its panels)
    prior: tuple = ()

    @property
    def cell(self):
        return sum(n for _,n,_ in self.parts)

    @property
    def expected(self):
        return {lang:5*self.cell for lang in ("ru","en")}


ORIGINAL = Intake(PACKAGE,SEED,((PANELS[0],12,1),(PANELS[1],48,5)))
REFRESH = Intake("refresh240-20261215-v1",2026121502,(("refresh240-development-v1",24,2),),
                 ((PACKAGE,PANELS),))

EXEMPLARS = Intake("exemplars240-20261215-v1",2026121503,(("exemplars240-context-v1",24,2),),
                   ((PACKAGE,PANELS),(REFRESH.name,tuple(k for k,_,_ in REFRESH.parts))))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def rank(tag, group, design=ORIGINAL):
    return hexdigest(canonical([design.name, tag, group]))


def normalized(text):
    return hexdigest(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode())


def elib(value):
    return str(value).strip() if str(value).strip().isdigit() and int(value) else None


def history(root, design=ORIGINAL):
    """Take every assignment, irrespective of generation, measurement or training status."""
    files = sorted(p for p in (root/"datasets").glob("*/manifest.json") if p.parent.name != design.name)
    files += sorted((root/"runs").glob("iter*/result/input/manifest.json"))
    check(files, "Missing input history")
    groups, raw, norm, ids, digests = set(), set(), set(), set(), []
    for path in files:
        docs = read(path)["documents"]
        digests.append(filehash(path))
        for d in docs:
            groups.add(d["duplicate_group"])
            raw.add(d["source_sha256"])
            ids.add(elib(d.get("elibID")))
            p = path.parent.joinpath(*safe_parts(d["path"]))
            check(p.resolve().is_relative_to(path.parent.resolve()) and filehash(p)==d["sha256"],
                  "Changed prior source")
            norm.add(normalized(p.read_bytes().decode()))
    for prior,_ in design.prior:
        archive = root/".runtime/day15"/(prior+".zip")
        with zipfile.ZipFile(archive) as z:
            prefix = prior+"/"
            m = z.read(prefix+"manifest.json")
            manifest = json.loads(m)
            check(manifest["dataset_id"]==prior and len(manifest["documents"])==manifest["count"]
                  and z.testzip() is None, "Damaged prior allocation")
            digests.append(hexdigest(m))
            for d in manifest["documents"]:
                data = z.read(prefix+d["path"])
                check(hexdigest(data)==d["sha256"], "Damaged prior text")
                groups.add(d["duplicate_group"])
                raw.add(d["source_sha256"])
                ids.add(elib(d.get("elibID")))
                norm.add(normalized(data.decode()))
    ids.discard(None)
    return groups, raw, norm, ids, sorted(digests)


def candidates(root, design=ORIGINAL):
    from selection.pool import load_pool, verified_bytes
    from selection.release import candidates as ordered
    from preprocessing import normalize

    pool = root/"local_pool"
    source, rows = load_pool(pool)
    groups, raw, norm, ids, manifests = history(root,design)
    history_count = len(groups)
    protected = set()
    for r in rows:
        key = r["duplicate_group"]
        if any(r[k] != "0" for k in ("meta_is_test","audit_is_test","audit_exact_cross_split")):
            protected.add(key)
    blocked = groups | protected
    for r in rows:
        if r["duplicate_group"] in blocked:
            ids.add(elib(r["meta_elibID"]))
            raw.add(r["sha256"])
            text, _ = normalize(verified_bytes(pool, r))
            norm.add(normalized(text))
    ids.discard(None)
    used = dict(history=manifests, historical_groups=history_count, protected_groups=len(protected),
                blocked_groups=len(blocked), excluded_norms=hexdigest(canonical(sorted(norm))))
    queues = ordered(rows, design.seed)
    for lang in ("ru", "en"):
        accepted = 0
        for family in queues[lang]:
            row = family[0]
            key = row["duplicate_group"]
            if key in blocked or any(r["sha256"] in raw or elib(r["meta_elibID"]) in ids for r in family):
                continue
            candidates = []
            for r in family:
                data = verified_bytes(pool, r)
                text, changes = normalize(data)
                check(len(text) == int(r["normalized_length"]), "Unexpected normalized length")
                candidates.append((r, data, text, changes, normalized(text)))
            if any(sig in norm for _, _, _, _, sig in candidates):
                continue
            blocked.add(key)
            raw.update(r["sha256"] for r in family)
            ids.update(x for r in family if (x:=elib(r["meta_elibID"])))
            norm.update(entry[4] for entry in candidates)
            yield source, used, family, candidates[0]
            accepted += 1
            if accepted == design.expected[lang]:
                break


def serialize(data):
    return (json.dumps(data, ensure_ascii=False, indent=2)+"\n").encode()


def pack(root, dest, design=ORIGINAL):
    """Build only the selected normalized inputs. Do not copy the catalog or previous texts."""
    from preprocessing import identity
    from selection import release
    from selection.release import PACKAGE_GUIDE, TEXT_GUIDE

    check(dest.name == design.name+".zip" and not dest.exists(), "Use a fresh private destination")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp)/dest.name
        counts, docs = Counter(), []
        with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
            def write(path, data):
                info = zipfile.ZipInfo(design.name+"/"+path, (2026,12,15,0,0,0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o600 << 16
                z.writestr(info, data)
            write("AGENTS.md", PACKAGE_GUIDE.encode())
            write("texts/AGENTS.md", TEXT_GUIDE.encode())
            for source, used, family, (row, data, text, changes, _) in candidates(root,design):
                lang, group = row["lang"], row["duplicate_group"]
                if counts[lang] == design.expected[lang]:
                    continue
                payload = text.encode()
                doc = dict(source_id=group, duplicate_group=group, source_file=row["file"],
                           path="texts/"+row["file"], lang=lang, sha256=hexdigest(payload),
                           source_sha256=row["sha256"], source_chars=int(row["length"]),
                           source_bytes=len(data), chars=len(text), bytes=len(payload), words=len(text.split()),
                           topic=row["meta_SRSTI"] or "unknown", SRSTI=row["meta_SRSTI"], year=row["meta_year"],
                           elibID=row["meta_elibID"], is_test=False, lang_score=float(row["lang_score"]),
                           is_imrad_article=row["is_imrad_article"]=="1", normalization=changes)
                if len(family)>1:
                    doc["group_aliases"] = [dict(file=r["file"], source_sha256=r["sha256"]) for r in family[1:]]
                docs.append(doc)
                write(doc["path"], payload)
                counts[lang] += 1
                if counts == design.expected:
                    break
            check(counts == design.expected, "Not enough distinct sources")
            for lang in design.expected:
                group = sorted((d for d in docs if d["lang"] == lang), key=lambda d:(d["chars"],d["source_id"]))
                for i, d in enumerate(group):
                    d["quintile"] = 1+5*i//len(group)
            manifest = dict(schema_version=1, dataset_id=design.name,
                            pool={k:source[k] for k in ("scan_id","policy_version","catalog_sha256")},
                            selection=dict(mode="fresh_group_v1", seed=design.seed, requested_count=len(docs),
                                           imrad_only=False, reserved_test_split_excluded=True, **used,
                                           release_code=filehash(Path(release.__file__)),
                                           pack_code=code_hash()),
                            normalization=identity(), count=len(docs), languages=dict(counts), documents=docs)
            write("manifest.json", serialize(manifest))
        with zipfile.ZipFile(target) as z:
            check(z.testzip() is None and len(z.namelist()) == len(docs)+3, "Corrupt package")
            for d in docs:
                check(hexdigest(z.read(design.name+"/"+d["path"])) == d["sha256"], "Package text drift")
        target.rename(dest)
    print(design.name, dict(counts), len(used["history"]), used["historical_groups"], used["protected_groups"],
          "sha256", filehash(dest), "manifest", hexdigest(serialize(manifest)), flush=True)

def partition(docs, design=ORIGINAL):
    check(len(docs) == 10*design.cell == len({d["source_id"] for d in docs}) ==
          len({d["duplicate_group"] for d in docs}) == len({d["sha256"] for d in docs}),
          "Nonunique sources")
    ids = [x for d in docs if (x:=elib(d["elibID"]))]
    check(len(set(ids)) == len(ids), "Duplicate publication")
    cells = defaultdict(list)
    for d in docs:
        check(d["is_test"] is False and d["duplicate_group"] == d["source_id"] and
              d["lang"] in design.expected and d["quintile"] in range(1,6), "Invalid private group")
        cells[d["lang"], d["quintile"]].append(d)
    check(len(cells)==10 and {len(v) for v in cells.values()}=={design.cell}, "Unequal cells")
    result = {k:[] for k,_,_ in design.parts}
    roles = {}
    for _, cell in sorted(cells.items()):
        group = sorted(cell, key=lambda x:rank("panel", x["source_id"],design))
        offset = 0
        for name,size,n in design.parts:
            members = group[offset:offset+size]
            offset += size
            result[name].extend(members)
            for i, d in enumerate(sorted(members,key=lambda x:rank("role",x["source_id"],design))):
                role = "validation" if i<n else "internal_test" if i<2*n else "train"
                roles[d["source_id"]] = dict(panel=name, role=role, group=d["duplicate_group"],
                                             h=d["sha256"], lang=d["lang"], quintile=d["quintile"])
    return result, roles


def write_once(path, data):
    if path.exists():
        check(path.is_file() and path.read_bytes()==data, "Conflicting file "+path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def admit(root, archive, sha, design=ORIGINAL):
    from pipeline.iteration import sources_from

    check(filehash(archive)==sha and archive.name==design.name+".zip", "Transport mismatch")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) == 10*design.cell+3 and
              sum(i.file_size for i in z.infolist()) < 2**30, "Unexpected input inventory")
        prefix = design.name+"/"
        m = z.read(prefix+"manifest.json")
        base = json.loads(m)
        check(base["dataset_id"]==design.name and base["count"]==10*design.cell and base["languages"]==design.expected
              and base["selection"]["seed"]==design.seed and base["selection"]["reserved_test_split_excluded"]
              and base["selection"]["pack_code"]==code_hash(), "Package configuration mismatch")
        docs = base["documents"]
        panels, roles = partition(docs,design)
        check(set(names)=={prefix+d["path"] for d in docs} |
              {prefix+k for k in ("manifest.json","AGENTS.md","texts/AGENTS.md")}, "Unexpected member")
        vault = root/"vault"/"iter002-science400-v2"/"result"/"input"
        previous = [vault, *(root/"datasets"/k for k in ("study60-continuation-v1","study260-replication-v1"))]
        for prior,parts in design.prior:
            seal = read(root/"checks"/(prior+".json"))
            check(seal["panel_sha256"] in base["selection"]["history"] and
                  set(seal["panels"])==set(parts),"Prior package not excluded")
            for panel in parts:
                folder = root/"datasets"/panel
                check(filehash(folder/"manifest.json")==seal["panels"][panel]["manifest_sha256"],
                      "Altered prior panel")
                previous.append(folder)
        occupied, normalized_prior, publications, raw = set(), set(), set(), set()
        history_sha = {}
        for folder in previous:
            saved, prior = sources_from(folder)
            for d in saved['documents']:
                raw.add(d['source_sha256'])
                publications.add(elib(d.get('elibID')))
            history_sha[folder.parent.name if folder==vault else folder.name] = filehash(folder/"manifest.json")
            for d in prior:
                occupied.add(d["duplicate_group"])
                normalized_prior.add(normalized(d["text"]))
                publications.add(elib(d.get("elibID")))
        publications.discard(None)
        new, payloads = set(), {}
        for d in docs:
            parts = safe_parts(d["path"])
            check(len(parts)==2 and parts[0]=="texts" and parts[1]==d["source_file"]
                  and parts[1].endswith(".txt") and parts[1][:-4].isdigit(), "Unsafe source")
            payload = z.read(prefix+d["path"])
            text = payload.decode()
            check(d["sha256"]==hexdigest(payload) and d["chars"]==len(text)
                  and d["bytes"]==len(payload) and d["words"]==len(text.split()), "Corrupt input")
            sig = normalized(text)
            check(sig not in normalized_prior and sig not in new and d["duplicate_group"] not in occupied
                  and elib(d["elibID"]) not in publications and d["source_sha256"] not in raw,
                  "Overlap with server history")
            new.add(sig)
            payloads[d["source_id"]] = payload
    receipt = dict(package_sha256=sha, panel_sha256=hexdigest(m), code=code_hash(), parents=history_sha,
                   roles=roles, panels={})
    for name, items in panels.items():
        dest = root/"datasets"/name
        counts = dict(Counter(d["lang"] for d in items))
        tab = dict(base, dataset_id=name, documents=items, count=len(items), languages=counts,
                   selection=dict(mode="fresh_partition_v1", parent=design.name, manifest_sha256=hexdigest(m),
                                  reserved_test_split_excluded=True, protocol=code_hash()))
        for d in items:
            write_once(dest/d["path"], payloads[d["source_id"]])
        write_once(dest/"manifest.json", serialize(tab))
        checked, source = sources_from(dest)
        check(checked==tab and len(source)==len(items), "Input API mismatch")
        summary = dict(manifest_sha256=filehash(dest/"manifest.json"), n=len(items), languages=counts,
                       package_sha256=sha, roles_sha256=hexdigest(canonical(roles)))
        write_once(root/"checks"/(name+".json"), serialize(summary))
        receipt["panels"][name] = summary
        print(name, len(items), counts, dict(Counter(r["role"] for r in roles.values() if r["panel"]==name)),
              summary["manifest_sha256"], flush=True)
    write_once(root/"checks"/(design.name+".json"), serialize(receipt))
    print("verified", len(new), "roles", hexdigest(canonical(roles)), flush=True)


def code_hash():
    return hexdigest(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack","admit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256")
    kinds = parser.add_mutually_exclusive_group()
    kinds.add_argument("--refresh",action="store_true")
    kinds.add_argument("--exemplars",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    design = EXEMPLARS if args.exemplars else REFRESH if args.refresh else ORIGINAL
    dest = args.archive.resolve()
    os.umask(0o077)
    if args.mode=="pack":
        check(dest.is_relative_to(root/".runtime") and args.sha256 is None, "Use a private ignored path")
        pack(root, dest, design)
    else:
        with lock(root/"checks"/(design.name+".lock")):
            admit(root, dest, args.sha256, design)


if __name__=="__main__":
    main()
