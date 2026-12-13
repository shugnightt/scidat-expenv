"""Assemble a private, unscored training view from verified parent releases.

All primary analyses use the untouched official cohorts. Review rules only
affect this separate view. No new generation, imputation or editing occurs.
"""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
import os
import zipfile

from pipeline.analysis import balance
from pipeline.io import canonical, filehash, hexdigest, lock, read, write_bytes
from pipeline.segment_source import documents, open_parent
from .assessment import ensure, statistics, segment_records
from .detector_transfer import WIDTH
from .independence import matches
from .paired_panel import ROLES
from .measured_panel import NAME
from .replication import STUDY, PILOT, FRESH, CONTROL, seal
from .release_screen import TAG, longest_repeat
from .writing import grams, words

VIEW = "v38-measured-internal-pairs-v1"
SCREEN = "before-archive-v1"
LIMIT = 50
RUNS = (PILOT, FRESH)


def journal(root):
    base = root / NAME
    registered = base / "split.json"
    split = read(registered)
    plan = root / "checks" / (STUDY + ".json")
    roles = read(plan)["roles"]
    check = root / "assessment/release-screen" / SCREEN
    rec = read(check / "receipt.json")
    ensure(split["source_plan"] == rec["plan"] == filehash(plan), "Role drift")
    ensure(rec["levels"][-1] == LIMIT and not rec["final"], "Screen settings")
    source = {}
    for run in RUNS:
        item = check / (run + ".json")
        ensure(rec["files"][run] == filehash(item), "Screen changed")
        src = read(item)
        base_run = root / "lab/runs" / run / "result"
        ensure(all(filehash(base_run / k) == v for k, v in src["input"].items()), "Inputs changed")
        ensure(not set(source).intersection(src["rows"]), "Repeated parent")
        for sid, v in src["rows"].items():
            ensure(roles[sid]["role"] == v["role"] and roles[sid]["lang"] == v["lang"] and
                   roles[sid]["sha256"] == v["source_sha256"], "Source identity")
            source[sid] = (run, v)
    roster = []
    for role in ROLES:
        for i in split["roles"][role]:
            run, obs = source[i]
            spec = roles[i]
            ensure(role == spec["role"] and (role == "train" or run == FRESH), "Wrong group")
            flags = [why for why, yes in (
                ("shared_50", obs["copy"] >= LIMIT),
                ("repeat_50", obs["repeat"] >= LIMIT),
                ("technical_tag", bool(obs["tags"]["g"]))) if yes]
            ensure(role == "train" or not flags, "Holdout requires separate review")
            roster.append(dict(source_id=i, run=run, lang=spec["lang"], role=role, flags=flags,
                               duplicate_group=spec["duplicate_group"], quintile=spec["quintile"],
                               rank_sha256=hexdigest(("scidat.balance.v1:42:" + i).encode()),
                               human=obs["source_sha256"], generated=obs["article_sha256"],
                               status="excluded" if flags else "ok", reason=",".join(flags) or None))
    ensure(len({v["duplicate_group"] for v in roster}) == len(roster), "Group leakage")
    ensure(Counter(f for r in roster for f in r["flags"]) ==
           {"shared_50":1, "repeat_50":1, "technical_tag":1} and sum(bool(r["flags"]) for r in roster)==2,
           "Review changed")
    balance([r for r in roster if r["role"] == "train"])
    counts = {role: dict(Counter(r["lang"] for r in roster if r["role"] == role and r["status"] == "ok"))
              for role in ROLES}
    ensure(all(not r["reason"] for r in roster if r["role"] != "train"), "Held-out exclusions")
    ensure(counts["train"]["en"] == counts["train"]["ru"], "Training language imbalance")
    ensure(all(counts[r] == split["counts"][r] for r in ROLES if r != "train"), "Changed held-out counts")
    sheet = dict(view=VIEW, cutoff_words=LIMIT, registration=filehash(registered),
                 screen=filehash(check / "receipt.json"), source_plan=filehash(plan),
                 screen_code=rec["implementation"], counts=counts, roster=roster)
    seal(root / "private" / VIEW / "membership.json", sheet)
    print("view", len(roster), counts, [(r["source_id"], r["lang"], r["reason"]) for r in roster
                                         if r["status"] != "ok"], flush=True)
    return sheet, source


def source_texts(root, roster):
    for run in RUNS:
        location = root / "lab/runs" / run / "result"
        meta = {r["source_id"]:r for r in read(location / "cohort.json")}
        for row in roster:
            if row["run"] != run:
                continue
            doc = meta[row["source_id"]]
            texts = {}
            for origin, field in (("human", "source"), ("generated", "article")):
                data = (location / doc[field + "_path"]).read_bytes()
                ensure(hexdigest(data) == row[origin] == doc[field + "_sha256"], "Changed body")
                texts[origin] = data.decode("utf-8")
            yield row, texts


def visibility(root, roster, source):
    import transformers
    from .detector_assets import verified
    path, _ = verified(root)
    tok = transformers.AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    ensure(tok.is_fast and tok.num_special_tokens_to_add(pair=False) == 2, "Native offsets unavailable")
    first = read(root / NAME / "split.json")["seeds"][0]
    plan = read(root / NAME / ("v38-"+str(first)) / "plan.json")
    ensure(plan["settings"]["width"] == WIDTH, "Detector width")
    docs = {(r["source_id"],r["label"]):r for r in plan["train"]}
    summary, repeated = {}, {}
    seen, cross = {}, Counter()
    for row, texts in source_texts(root, roster):
        sid = row["source_id"]
        full, visible = {}, {}
        marks = None
        for label, (origin, body) in enumerate(texts.items()):
            full[origin] = words(body)
            # One marker per document per normalized word sequence.
            for fingerprint in {hexdigest(" ".join(g).encode()) for g in grams(full[origin], LIMIT)}:
                current = (sid, origin, row["role"])
                other = seen.get(fingerprint)
                if other is None:
                    seen[fingerprint] = current
                else:
                    # Include every combination even for a sequence in 3+ documents.
                    previous = repeated.get(fingerprint, [other])
                    for prior in previous:
                        if prior[0] != sid:
                            cross[tuple(sorted([prior, current]))] += 1
                    repeated[fingerprint] = previous + [current]
            if row["role"] != "train":
                continue
            item = docs[sid, label]
            enc = tok(body, add_special_tokens=False, truncation=False, return_offsets_mapping=True,
                      return_attention_mask=False, verbose=False)
            ensure(item["sha"] == row[origin] and item["length"] == len(enc.input_ids), "Training identity")
            stop = min(WIDTH, len(enc.input_ids))
            end = max(b for a, b in enc.offset_mapping[:stop])
            visible[origin] = words(body[:end])
            if origin == "generated":
                marks = [m.start() for m in TAG.finditer(body) if m.end() <= end]
        if row["role"] != "train":
            continue
        v = source[sid][1]
        pre, _ = matches(visible["human"], visible["generated"], 10)
        g, _ = matches(full["human"], visible["generated"], 10)
        h, _ = matches(visible["human"], full["generated"], 10)
        rep = longest_repeat(visible["generated"])
        summary[sid] = dict(lang=row["lang"], common=v["copy"], repeat=v["repeat"],
                            shared_visible_in_both=pre[0]["length"] if pre else 0,
                            shared_visible_in_g=g[0]["length"] if g else 0,
                            shared_visible_in_h=h[0]["length"] if h else 0,
                            repeat_visible_in_g=rep["length"] if rep else 0, tag_visible=bool(marks))
    ensure(2*len(summary) == len(docs), "Missing training pair")
    result = dict(training=summary, cross_source_50=[dict(pair=[list(x) for x in k], distinct_grams=v)
                  for k,v in sorted(cross.items())], width=WIDTH, code=filehash(Path(__file__)))
    for r in roster:
        if r["flags"]:
            print("review", r["source_id"], summary[r["source_id"]], flush=True)
    print("training", len(summary), "cross-parent 50-word matches", len(cross),
          "of which across roles", sum(k[0][2] != k[1][2] for k in cross), flush=True)
    seal(root / "private" / VIEW / "visibility.json", result)


def observations(folder):
    from research_reproduction.sampling import stream_jsonl
    a = folder / "observations.jsonl"
    ensure(filehash(a) == read(folder / "summary.json")["observations_sha256"], "Observation hash")
    return [r for r in stream_jsonl(a) if r["official"]]


def sensitivity(root, roster, stage):
    folder = root / "private" / VIEW
    target = root / ("primary-whole-260-v1" if stage == "early" else ".")
    fresh = {r["source_id"]:r for r in roster if r["run"] == FRESH}
    flags = {i for i,r in fresh.items() if r["flags"]}
    cuts = {"primary": set(), **{"without_"+i: {i} for i in sorted(flags)}, "without_flags":flags,
            "kept_in_view":{i for i,r in fresh.items() if r["status"] != "ok"}}
    results = {}
    for fmt in (["whole"] if stage == "early" else ["whole", "segments"]):
        whole = {name:observations(target / "assessment" / name / "whole") for name in (CONTROL, FRESH)}
        ensure({v["pair_id"] for v in whole[FRESH]} == set(fresh), "Incompatible membership")
        for name, rows in whole.items():
            for r in rows:
                pid = r["pair_id"]
                if pid in fresh and (name == FRESH or r["origin"] == "human"):
                    ensure(r["text_sha256"] == fresh[pid][r["origin"]], "Paired body")
        for name in (CONTROL, FRESH):
            all_rows = observations(target / "assessment" / name / fmt)
            for tag, drop in cuts.items():
                ids = set(fresh)-drop
                selected = [r for r in all_rows if r["pair_id"] in ids]
                if fmt == "whole":
                    ensure(len(selected) == len(ids)*2, "Changed sample size")
                table = {scope:statistics([r for r in selected if scope == "all" or r["lang"] == scope])
                         for scope in ("all", "ru", "en")}
                results[f"{fmt}/{name}/{tag}"] = table
                if name == FRESH:
                    print(fmt, tag, table["all"]["n"],
                          [round(table["all"][k], 7) for k in ("kl_tts", "delta", "kl_shuffle")], flush=True)
    seal(folder / ("sensitivity-"+stage+".json"), dict(arms=results,
         membership=filehash(folder / "membership.json"), code=filehash(Path(__file__))))


def delivery(root, sheet):
    from pipeline.segments import verify_release
    output = root / "private" / VIEW
    checked = read(root / NAME / "archive-check.json")
    ensure(checked["split"] == sheet["registration"], "Unconfirmed detector membership")
    check = read(output / "visibility.json")
    ensure(check["code"] == filehash(Path(__file__)), "Review code changed")
    ensure(not any(a["pair"][0][2] != a["pair"][1][2] for a in check["cross_source_50"]),
           "Review cross-role matches before preparing a training view")
    kept = {r["source_id"]:r for r in sheet["roster"] if r["status"] == "ok"}
    rows, pieces, parents = [], [], {}
    for run in RUNS:
        ref = root / "lab/exports" / (run+".zip")
        sec_id = run+"-gt5000-sat-v1"
        sec = root / "lab/exports/segments" / sec_id
        with open_parent(ref) as archive:
            ensure(archive.lineage == checked["archives"][run], "Unexpected parent")
            docs = documents(archive)
            ok = verify_release(sec, archive, docs, expected_id=sec_id)
            ensure(ok["boundary"] == "verified_segments_ready", "Unverified segments")
            parents[run] = dict(whole=archive.lineage, segment_id=sec_id, segments=filehash(sec/"segments.zip"))
            ledgers, records, joins = segment_records(sec)
            keys = {}
            for doc in docs:
                sid, origin = doc["source_id"], doc["origin"]
                if sid not in kept:
                    continue
                pair = kept[sid]
                ensure(pair["run"] == run and pair[origin] == doc["article_sha256"] and
                       pair["duplicate_group"] == doc["duplicate_group"] and pair["lang"] == doc["lang"],
                       "Unexpected member")
                raw = archive.bytes(doc["article_path"])
                key = doc["parent_document_id"]
                ensure(key not in keys and hexdigest(raw) == pair[origin], "Document mismatch")
                extra = ledgers[key]
                row = dict(document=key, source_id=sid, role=pair["role"], run=run, lang=pair["lang"],
                           origin=origin, label=int(origin=="generated"), sha256=pair[origin],
                           text=raw.decode(), group=doc["source_group_id"], segment_ids=extra["segment_ids"],
                           remainder=extra["remainder"])
                rows.append(row)
                keys[key] = row
            for segment, link in zip(records, joins, strict=True):
                key = link["parent_document_id"]
                if key not in keys:
                    continue
                src = keys[key]
                text = segment["text"]
                ensure(text == src["text"][link["start"]:link["end"]] and len(text)>5000 and
                       hexdigest(text.encode()) == link["sha256"] and link["segment_id"] == segment["segment_id"]
                       == src["segment_ids"][link["ordinal"]-1], "Bad segment reference")
                pieces.append(dict(segment=link["segment_id"], document=key, source_id=src["source_id"],
                                   group=src["group"], role=src["role"], lang=src["lang"], label=src["label"],
                                   ordinal=link["ordinal"], start=link["start"], end=link["end"], text=text,
                                   sha256=link["sha256"]))
    ensure(Counter((r["source_id"],r["label"]) for r in rows) ==
           Counter((i,k) for i in kept for k in (0,1)), "Broken pairs")
    ensure(Counter(s for r in rows for s in r["segment_ids"]) == Counter(r["segment"] for r in pieces),
           "Segment population")
    def jsonl(records):
        return b"".join(canonical(r)+b"\n" for r in records)
    manifest = dict(view=VIEW, parents=parents, scope="private-research-only",
                    counts=sheet["counts"], n_documents=len(rows), n_segments=len(pieces),
                    full_labels={"0":"human", "1":"generated"}, membership=filehash(output/"membership.json"),
                    roles="unchanged from paired-transfer plan; case exclusions and balancing within train only",
                    limits="No claim of factual accuracy or public distribution rights. Primary performance "
                           "estimates belong to the unfiltered parent experiment, not this derivative.",
                    code=filehash(Path(__file__)))
    files = {"documents.jsonl":jsonl(rows), "segments.jsonl":jsonl(pieces),
             "membership.json":(output/"membership.json").read_bytes()}
    manifest["files"] = {k:dict(bytes=len(v), sha256=hexdigest(v)) for k,v in files.items()}
    files["manifest.json"] = canonical(manifest)+b"\n"
    dest = output / (VIEW+".zip")
    if not dest.exists():
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            for name, data in files.items():
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o600 << 16
                archive.writestr(info, data)
        write_bytes(dest, buf.getvalue())
    with zipfile.ZipFile(dest) as z:
        ensure(len(z.namelist()) == len(files) and set(z.namelist()) == set(files)
               and z.testzip() is None and all(z.read(k) == v for k,v in files.items()), "Bad view ZIP")
    receipt = dict(zip=filehash(dest), bytes=dest.stat().st_size, documents=len(rows), segments=len(pieces),
                   scope="private-research-only", manifest=hexdigest(files["manifest.json"]))
    seal(output / "verified-view.json", receipt)
    print("verified internal view", receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("plan", "visibility", "early", "final", "package"))
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    os.umask(0o077)
    with lock(root/"private"/VIEW/".lock"):
        sheet, source = journal(root)
        if opt.mode == "visibility":
            visibility(root, sheet["roster"], source)
        elif opt.mode in ("early", "final"):
            sensitivity(root, sheet["roster"], opt.mode)
        elif opt.mode == "package":
            delivery(root, sheet)


if __name__ == "__main__":
    main()
