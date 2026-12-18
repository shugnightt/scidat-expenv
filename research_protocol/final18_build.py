"""Seal disjoint 500+500 and ordered reserves, then build isolated server checkouts."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

from generation.records import read_record, digest
from pipeline.io import filehash, hexdigest, lock, read, save
from pipeline.iteration import sources_from
from . import night18_panels as panels, night18_build as night, choices18_retry
from .replication import seal

require, git = night.require, night.git
PILOT = "final18-pilot-v1"
BLOCKS = tuple(f"final18-b{i:02d}-v1" for i in range(1,21))
PARENTS = panels.BLOCKS[20:30] + panels.BLOCKS[10:20]
POLICY = Path(__file__).with_name("final18_quality.py")
BASE = Path(__file__).resolve().parents[1]
FIELDS = ("source_id", "duplicate_group", "sha256", "source_sha256", "elibID")
DESIGN = "final18-independent-v1"


def unique_ids(docs, k):
    return {str(d[k]).strip().casefold() for d in docs if d.get(k) and str(d[k]).strip() not in ("0","")}


def certify(root, candidates):
    """Include *all* assigned sources in old runs, even those without a request."""
    data, runs, journals, attempts = [], {}, 0, 0
    paths = sorted((root / "lab/runs").iterdir())
    manifests = {name: filehash(root / "datasets" / name / "manifest.json") for name in PARENTS}
    require(len(manifests) == 20 and all(not (root / "lab/runs" / name).exists() for name in PARENTS),
            "Parent has started")
    keys = {k: unique_ids(candidates, k) for k in FIELDS}
    require(all(len(s) == 2000 for s in keys.values()) and all(d["is_test"] is False for d in candidates),
            "Insufficient number of independent sources")
    folders = {hexdigest(d["source_id"].encode()) for d in candidates}
    for path in paths:
        if path.name.startswith(".") or not path.is_dir():
            continue
        require(path.name not in BLOCKS, "Final generation already started")
        manifest = path / "result/input/manifest.json"
        docs = read(manifest)["documents"]
        data.extend(docs)
        runs[path.name] = filehash(manifest)
        gen = path / "result/generation/documents"
        if gen.is_dir():
            require(folders.isdisjoint(p.name for p in gen.iterdir()), "Assigned to a generation journal")
            for f in gen.glob("*/*/request.json"):
                r = read_record(f)
                require(str(r["source_id"]).casefold() not in keys["source_id"], "Previously requested")
                journals += 1
            attempts += sum(1 for _ in gen.glob("*/*/attempt-*.json"))
    seen = {k: unique_ids(data, k) for k in FIELDS}
    for k in FIELDS:
        require(seen[k].isdisjoint(keys[k]), "Prior " + k)
    require((seen["sha256"] | seen["source_sha256"]).isdisjoint(keys["sha256"] | keys["source_sha256"]),
            "Input hash overlap")
    require((seen["source_id"] | seen["duplicate_group"]).isdisjoint(keys["source_id"] | keys["duplicate_group"]),
            "Source group overlap")
    # Old and current prompts must not embed part of a candidate. All candidate
    # documents are excluded from past examples through the intake grouping too.
    import re
    def spans(text):
        w = re.findall(r"[^\W_]+", text.casefold())
        return (tuple(w[i:i+15]) for i in range(len(w)-14))
    exemplars = set()
    def strings(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                yield from strings(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from strings(v)
        elif isinstance(obj, str):
            yield obj
    for name in runs:
        snap = root / "lab/runs" / name / "result/generation/snapshot.json"
        if snap.is_file():
            for content in strings(read_record(snap)["pair"]):
                exemplars.update(spans(content))
    for content in strings(night.forms(PILOT, PILOT)):
        exemplars.update(spans(content))
    for d in candidates:
        require(exemplars.isdisjoint(spans(d["text"])), "Prompt overlap " + d["source_id"])
    return dict(assignments=len(data), historical={k:len(v) for k,v in seen.items()},
                runs=runs, requests=journals, attempts=attempts, prompt_grams=len(exemplars),
                available={k:len(v) for k,v in keys.items()}, parents=manifests)


def panel(root):
    fname = root / "checks" / (DESIGN + ".json")
    with lock(fname.with_suffix(".lock")):
        require(not fname.exists(), "Panel already sealed")
        rows, roles = panels._accepted(root)
        chunks = dict(zip(panels.BLOCKS, panels._split(rows, roles), strict=True))
        sector = read(root / "checks" / (panels.PANEL + "-blocks.json"))
        for name in PARENTS:
            path = root / "datasets" / name
            require(filehash(path / "manifest.json") == sector["manifests"][name] and
                    sorted(chunks[name], key=lambda d:panels._rank(name+":order",d)) == sources_from(path)[1],
                    "Old block contents changed")
        candidates = [d for name in PARENTS for d in chunks[name]]
        proof = certify(root, candidates)
        order, manifests = [], {}
        for i, (name, old) in enumerate(zip(BLOCKS, PARENTS, strict=True)):
            docs = chunks[old]
            manifests[name] = panels._write(root, panels.PANEL, name, docs, dict(
                pilot=False, design=DESIGN, parent_block=old, parent_sha=proof["parents"][old],
                block=i+1, reserve=(i>=10), detector_roles=["train","test"]))
            for d in sorted(docs, key=lambda x:panels._rank(DESIGN, x)):
                sid = d["source_id"]
                role = "train" if roles[sid]["role"] == "train" else "test"
                order.append(dict(source_id=sid, lang=d["lang"], h=d["sha256"], quintile=d["quintile"],
                                  group=d["duplicate_group"], publication=str(d["elibID"]), role=role,
                                  block=name, reserve=i>=10))
        for reserve in (True,False):
            counts = Counter((d["lang"],d["quintile"],d["role"]) for d in order if d["reserve"]==reserve)
            require(counts == {(l,q,s):n for l in ("ru","en") for q in range(1,6)
                               for s,n in (("train",80),("test",20))}, "Unbalanced roles")
        seal(fname, dict(design=DESIGN, intake=panels.SHA256, proof=proof,
                         members=order, manifests=manifests, version=git(BASE,"rev-parse","HEAD")))
        print("Sealed", filehash(fname), len(proof["runs"]), "runs",
              proof["requests"], "requests", proof["attempts"], "attempts", proof["available"], flush=True)


def pilot(root):
    folder = root / "datasets" / panels.PILOT
    _, docs = sources_from(folder)
    require(len(docs) == 4 and all(x["is_test"] is False for x in docs), "Pilot inputs")
    panels._write(root, panels.replay.PANEL, PILOT, docs,
                  dict(pilot=True, design=DESIGN, parent_block=panels.PILOT,
                       parent_sha=filehash(folder / "manifest.json")))


def build(root, name):
    require(name in (PILOT, *BLOCKS), "Bad run name")
    src = BASE
    dst = root / "code" / name
    receipt = root / "checks" / (name + "-code.json")
    data = root / "datasets" / name / "manifest.json"
    panel_sha, policy_sha = filehash(data), filehash(POLICY)
    if name != PILOT:
        require(read(root / "checks" / (DESIGN+".json"))["manifests"][name] == panel_sha, "Unsealed panel")
    ref = git(src, "rev-parse", "HEAD")
    require(not git(src, "status", "--porcelain", "--untracked-files=no"), "Need clean driver")
    require(not dst.exists() and not dst.is_symlink() and not receipt.exists(), "Build exists")
    git(src, "clone", "-q", "--local", str(src), str(dst))
    require(git(dst,"rev-parse","HEAD") == ref, "Clone drift")
    night.configure(dst, name, POLICY, read(data))
    choices18_retry.install(dst)
    require(filehash(dst / "generation/night18_quality.py") == policy_sha, "Policy drift")
    for f in (".runtime", ".env"):
        (dst / f).symlink_to((root / "release-validation" / f).resolve(strict=True))
    env = dict(os.environ, PYTHONPATH=str(dst))
    subprocess.run([sys.executable, "-B", "-m", "research_protocol.night18_build",
                    str(root), name, "--verify"], cwd=dst, env=env, check=True)
    require(filehash(data) == panel_sha, "Panel changed")
    git(dst,"add","--","generation","pipeline/iteration.py","pipeline/segment_source.py",
        "transforms/dictionaries.py","prompts/pair.json")
    owner, email = git(src, "show", "-s", "--format=%an%x00%ae", ref).split("\0")
    for role in ("AUTHOR","COMMITTER"):
        env["GIT_"+role+"_NAME"], env["GIT_"+role+"_EMAIL"] = owner,email
    git(dst, "commit", "-qm", "Materialize " + name + " from " + ref, env=env)
    seal(receipt,dict(source=ref, run_id=name, git_head=git(dst,"rev-parse","HEAD"),
                      panel=panel_sha, policy=policy_sha, pair=filehash(dst/"prompts/pair.json"),
                      profile=filehash(dst/"profiles/final.json"), builder=filehash(Path(__file__)),
                      retry=filehash(Path(choices18_retry.__file__))))
    print("Built", name, ref, filehash(receipt), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("operation", choices=("panel","pilot","build"))
    cli.add_argument("--first", type=int, default=1)
    cli.add_argument("--last", type=int, default=11)
    args = cli.parse_args()
    root = args.root.resolve(strict=True)
    if args.operation == "panel":
        panel(root)
    elif args.operation == "pilot":
        pilot(root)
        build(root,PILOT)
    else:
        require(1 <= args.first <= args.last <= len(BLOCKS), "Bad range")
        for name in BLOCKS[args.first-1:args.last]:
            build(root,name)
