"""Repeat both real text operations on the entire shared replication panel.

No result here changes the seed-42 comparison. Use the same eight operator
streams and the same full E5 code as in the smaller panel. Check against both
verified releases when they arrive.
"""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import random
import shutil
import sys

from .assessment import ensure
from .priority_whole import IDS, PREFIX, freeze, retrieve, material

AREA = "replication-operators-eight-v2"


class Stage:
    """Expose the exact same checkpoint API used by repeat_operators.basis."""
    def __init__(self, path):
        from pipeline.io import read
        self.path = path
        self.files = {p.relative_to(path).as_posix()
                      for p in (path / "measurement-checkpoints").glob("*/e5-full-*.json")}
        self.method = read(path / "measurement-checkpoints/method.json")

    def json(self, name):
        from pipeline.io import read, safe_parts
        if name == "measurement-checkpoints/method.json":
            return self.method
        return read(self.path.joinpath(*safe_parts(name)))


def prepare(root, area):
    from .shift_context import STUDY
    from pipeline.io import canonical, hexdigest, read, save, filehash
    from transforms import shuffle
    from transforms.lexical import substitute_available
    from measurement.engine import configuration, digest
    from . import repeat_operators as rep
    from .uncertainty import load
    top = root / PREFIX
    evidence = root / STUDY
    check = read(evidence / "combined.json")
    ensure(check["preview"] == filehash(evidence / "preview.json"), "Unconfirmed measured panel")
    meta = read(top / "inputs.json")
    inputs = [load(top / "assessment" / run / "whole") for run in IDS]
    groups = [{(r["source_id"], r["origin"]): r for r in rows} for rows, ref in inputs]
    keys = set(groups[0]) & set(groups[1])
    ids = {i for i, orig in keys}
    ensure(len(ids) == 256 and keys == {(i, o) for i in ids for o in ("human", "generated")},
           "Expected complete common pairs")
    ensure(all(groups[0][i, "human"] == groups[1][i, "human"] for i in ids), "Human data changed")
    ensure(sum(groups[0][i, "human"]["lang"] == "ru" for i in ids) == 128, "Unexpected language balance")
    fixed = dict(version=filehash(Path(__file__)), operator=filehash(Path(rep.__file__)),
                 primary=[s["observations_sha256"] for rows, s in inputs], common=sorted(ids),
                 combined=filehash(evidence / "combined.json"), panel=filehash(top / "inputs.json"),
                 rounds=rep.ROUNDS, stream=rep.KEY)
    freeze(area / "registration.json", fixed)
    ensure(shutil.disk_usage(root).free > (62 << 30), "Disk reserve")
    readers = {}
    basis_h = {}
    for idx, run in enumerate(IDS):
        _, supplied, _, _, data, hashes = material(root, run)
        ensure(hashes == meta["runs"][run], "Parent inputs changed")
        cfg = deepcopy(supplied)
        cfg["measurement"]["shift_profiles"] = ["main"]
        stage = Stage(top / run / "shifts")
        observed, receipt = retrieve(stage.path)
        ensure(digest(stage.method) == receipt["method"] and
               stage.method["settings"] == configuration(cfg), "Changed full-coverage settings")
        records = dict(basis_h)
        for sample in data:
            i, side = sample["source_id"], sample["origin"]
            if i not in ids or (idx and side == "human"):
                continue
            row = observed[i, side]
            lang = sample["lang"]
            text = sample["text"]
            sha = row["text_sha256"]
            ensure(hexdigest(text.encode()) == sha and row["lang"] == lang and
                   all(row[k] == groups[idx][i, side][k]
                       for k in ("text_sha256", "lang", "perturbation", "shuffle", "status")) and
                   row["status"] == "ok", "Incorrect E5 document")
            trace = rep.checked_trace(stage, row, text)
            ident = hexdigest(canonical([rep.KEY, i, side, lang, sha, row["measurement_signature"]]))
            manifest = area / "operators" / (ident + ".json")
            record = dict(source_id=i, origin=side, lang=lang, sha=sha,
                          quintile=groups[idx][i, side]["quintile"],
                          signature=row["measurement_signature"], official=trace["signature"])
            if not manifest.exists():
                positions, available, prior = rep.basis(stage, row, text, trace, readers)
                rounds = []
                for number in range(rep.ROUNDS):
                    words = rep.operation(number, i, side, lang, "eligible_words")
                    order = rep.operation(number, i, side, lang, "reverse")
                    changed, log = substitute_available(text, positions, available, .7, random.Random(words))
                    permuted, _, _ = shuffle(text, trace["spans"], .7, random.Random(order))
                    ensure(changed and permuted and log["k"] == trace["perturbation_trace"]["k"], "Unequal dose")
                    rounds.append(dict(perturbed=changed, shuffled=permuted, words=words, reverse=order))
                save(manifest, dict(metadata=record, text=text, cache=prior, rounds=rounds))
            else:
                prior = read(manifest)
                ensure(prior["metadata"] == record and prior["text"] == text and
                       len(prior["rounds"]) == rep.ROUNDS, "Unexpected repeat manifest")
            records[ident] = dict(record, manifest_sha256=filehash(manifest))
            if side == "human":
                basis_h[ident] = records[ident]
            if len(records) % 40 == 0:
                print(run, len(records), "of", len(keys), flush=True)
        ensure(len(records) == len(keys), "Incomplete preparation")
        freeze(area / "plans" / (run + ".json"), dict(
            key=rep.KEY, observations=fixed["primary"][idx], cfg=configuration(cfg),
            rounds=rep.ROUNDS, records=records, code=fixed["operator"],
            registration=filehash(area / "registration.json")))
    docs, _ = rep.plans(area, IDS)
    print("prepared", len(docs), "distinct inputs and", len(ids), "paired parents", flush=True)


def validate(root, area, final=False):
    from .shift_context import STUDY
    from pipeline.io import filehash, read
    from . import repeat_operators as rep
    from .uncertainty import load
    import numpy as np
    signed = read(area / "registration.json")
    ensure(signed["version"] == filehash(Path(__file__)) and signed["operator"] == filehash(Path(rep.__file__))
           and signed["combined"] == filehash(root / STUDY / "combined.json"), "Different code or cohort")
    for run in IDS:
        spec = read(area / "plans" / (run + ".json"))
        ensure(spec["registration"] == filehash(area / "registration.json"), "Unregistered plan")
    docs, _ = rep.plans(area, IDS)
    ensure(len(docs) == 768 and all(filehash(area / "operators" / (k + ".json")) == v["manifest_sha256"]
                                   for k, v in docs.items()), "Changed operator files")
    if not final:
        return
    agreement = read(root / PREFIX / "agreement.json")
    ensure(set(agreement) == set(IDS) and all(not any(x["differences"].values())
                                            for x in agreement.values()), "Conflicting measurements")
    receipts = {}
    for index, run in enumerate(IDS):
        rows, summary = load(root / "assessment" / run / "whole")
        ensure(agreement[run]["files"] == [signed["primary"][index], summary["observations_sha256"]],
               "Different comparison")
        lookup = {(r["source_id"], r["origin"]): r for r in rows}
        records = read(area / "plans" / (run + ".json"))["records"]
        for r in records.values():
            obs = lookup[r["source_id"], r["origin"]]
            ensure((r["sha"], r["lang"], r["quintile"]) ==
                   (obs["text_sha256"], obs["lang"], obs["quintile"]), "Archive identity mismatch")
        receipts[run] = summary["observations_sha256"]
    result = area / "contrasts" / (AREA + ".json")
    report = read(result)
    for scope, s in report["scopes"].items():
        a, b = [s["measures"][run] for run in IDS]
        ensure(a["n"] == b["n"] == (256 if scope == "ALL" else 128), "Unexpected comparison")
        print(scope, "KL shuffle", *[np.mean(m["permutation_by_round"]) for m in (a, b)], flush=True)
    freeze(area / "verified.json", dict(report=filehash(result), archives=receipts,
                                        agreement=filehash(root / PREFIX / "agreement.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("prepare", "measure", "compare", "verify"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    checkout = (root / "code" / IDS[0]).resolve(strict=True)
    ensure(checkout.parent == (root / "code").resolve(), "Invalid checkout")
    sys.path.insert(0, str(checkout))
    os.chdir(checkout)
    import run
    from pipeline.io import lock
    from . import repeat_operators as rep
    ensure(Path(rep.__file__).resolve().parent == Path(__file__).resolve().parent,
           "Repeat module from a different checkout")
    run.runtime_environment(False)
    os.umask(0o077)
    area = root / "assessment" / AREA
    with lock(area / ".lock"):
        if args.mode == "prepare":
            prepare(root, area)
        else:
            validate(root, area, args.mode == "verify")
            if args.mode == "measure":
                rep.execute(area, IDS)
            elif args.mode == "compare":
                rep.summarize(area, list(IDS), AREA)
        print("complete", args.mode, flush=True)


if __name__ == "__main__":
    main()
