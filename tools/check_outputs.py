"""Read-only cross-check of report tables, figures, coverage and paired segments.

Run from the root with 'python tools/check_outputs.py studies/STUDY'.
Reads the latest published prefix. No model calls, no source text output.
"""
from collections import Counter
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

FIELDS = ("kltts", "delta", "klshuffle", "w1_tts", "w1_syn", "w1_shuffle")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def number(x):
    return "—" if x is None else f"{x:,.6f}".replace(",", " ").replace(".", ",").replace("-", "−")


def validate_page(reports, stem, readings):
    page = (reports / (stem + ".html")).read_text(encoding="utf-8")
    data = load(reports / (stem + ".json"))
    obs = data["observations"]
    check(len(readings) == len(obs), "Measurement count")
    for row in obs:
        ref = readings.pop((row["source_id"], row["origin"]))
        check(all(ref[k] == row[k] for k in ("text_sha256", "lang", "tts", "perturbation", "shuffle", "phd")),
              "Report drift from raw measurements")
    check(not readings, "Extra measurements")
    table = page.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    for scope in ("all", "ru", "en"):
        stats = data["stats"][scope]
        target = [x for x in obs if scope == "all" or x["lang"] == scope]
        n = stats["n"]
        check(n * 2 == len(target), "Report count")
        expected = '<th scope="row">' + scope.upper() + "</th><td>" + str(n) + "</td>"
        expected += "".join("<td>" + number(stats[k]) + "</td>" for k in FIELDS)
        check(expected in table, "Report table mismatch " + scope)
        if n:
            for field, metric in zip(("tts","perturbation","shuffle"), FIELDS[3:], strict=True):
                a, b = [sorted(d[field] for d in target if d["origin"] == o) for o in ("human", "generated")]
                check(len(a) == len(b) == n, "Class balance")
                w = math.fsum(abs(x-y) for x,y in zip(a,b,strict=True))/n
                check(math.isclose(w, stats[metric], abs_tol=1e-12), metric)
        if n > 1 and stats["klshuffle"] is not None:
            check(len(stats["alignments"]) == 128, "Shuffle schedule")
    charts = re.findall(r'<img [^>]*src="data:image/svg\+xml;base64,([^"]+)"', page)
    files = sorted(reports.glob(data["unit"]+"-*.svg"))
    check(len(charts) == len(files) == 4, "Figure count")
    check(Counter(base64.b64decode(b, validate=True) for b in charts) ==
          Counter(f.read_bytes() for f in files), "Inline figure differs from SVG file")
    for f in files:
        check(ET.parse(f).getroot().tag.endswith("svg"), "Invalid SVG")
    print(stem, "OK", {k:s["n"] for k,s in data["stats"].items()}, "4 SVG, 3 scopes, 6 indicators")


def audit(folder):
    root = folder.resolve().parents[1]
    state = load(folder / "state.json")
    n = state["published"]
    check(n > 0 and n <= len(state["batches"]), "No complete report")
    plan = load(folder / "plan.json")
    samples = {"articles":{}, "segments":{}}
    counts = Counter()
    longest = 0
    used = set()
    for b in state["batches"][:n]:
        run = b["id"]
        check(b["status"] == "done", "Unfinished batch")
        result = root/"runs"/run/"result"
        parts = folder/"segments"/run
        valid = load(folder/"verified"/(run+".json"))
        check(sha(root/"exports"/(run+".zip")) == valid["zip_sha256"] == b["archive"], "ZIP hash")
        check(valid["accepted"] == b["accepted"], "Batch selection")
        ids = set(b["accepted"]["ru"] + b["accepted"]["en"])
        check(not used.intersection(ids), "Duplicate parents")
        used.update(ids)
        for q in load(folder/"quality"/(run+".json")):
            if q["source_id"] in ids:
                a = q["attempts"][-1]
                check(a["stage"]=="article" and a["state"]=="succeeded", "Missing answer")
                longest = max(longest, a["casefold"]["longest"])
        check(longest < 30, "Copied source span")
        ends = load(parts/"ends.json")["ends"]
        parents = load(parts/"parents.json")
        check(len(parents)==2*len(ids) and {d["source_id"] for d in parents} == ids, "Parent count")
        retained = 0
        for first, second in zip(parents[::2], parents[1::2], strict=True):
            check(first["source_id"]==second["source_id"] and first["origin"]!=second["origin"], "Lineage")
            sizes = []
            for side in (first, second):
                cuts = [0]
                for end in ends[side["parent_document_id"]]:
                    if end > cuts[-1] + 2000:
                        cuts.append(end)
                check(cuts == side["available_offsets"], "Segment boundary")
                sizes.append(len(cuts)-1)
            check(first["kept"] == second["kept"] == min(sizes), "Asymmetric segment count")
            retained += min(sizes)
        receipt = load(parts/"run-receipt.json")
        check(retained == receipt["candidate_pairs"], "Segment count")
        for k, expected in receipt["files"].items():
            check(sha(parts/(k+".json")) == expected, "Segment hash "+k)
        for name, path in (("articles",result), ("segments",parts)):
            rows = load(path/"measurements.json")
            if name == "segments":
                check(len(rows)==retained*2,"Segment measurements")
                rows = [r for pair in zip(rows[::2], rows[1::2], strict=True)
                        if all(x["status"]=="ok" for x in pair) for r in pair]
                check(len(rows)==receipt["accepted_pairs"]*2, "Paired segment exclusions")
            else:
                rows = [r for r in rows if r["source_id"] in ids]
                check(len(rows)==len(ids)*2, "Article measurements")
            for r in rows:
                key = (r["source_id"], r["origin"])
                check(key not in samples[name] and r["status"]=="ok", "Duplicate or invalid measurement")
                samples[name][key] = {k:r[k] for k in ("text_sha256", "lang", "tts", "perturbation", "shuffle", "phd")}
                t, w = r["token_coverage"], r["window_coverage"]
                check(t["n_tokens"]==w["covered"]==w["n_tokens"] and w["width"]==100 and w["stride"]==32
                      and w["n_valid"]==w["n_windows"]==len(r["windows"]), "Windows")
                for c in [t, *r["e5_coverage"].values()]:
                    if c is not None:
                        check(c["tokens_covered"]==c["n_tokens"] and c["truncated_tokens"]==0, "Encoder coverage")
                counts[name+"_tokens"] += t["n_tokens"]
                counts[name+"_windows"] += w["n_windows"]
    check(not used.intersection(plan["prior_accepted"]), "Prior selection leak")
    if state["status"]=="complete":
        check(n==len(state["batches"]) and set(load(folder/"selected.json")["accepted"])==used, "Final roster")
        check(state["accepted"]=={"ru":plan["target"], "en":plan["target"]}, "Final quotas")
    for stem, rows in samples.items():
        validate_page(folder/"reports", stem, rows)
    print("Batches", n, "accepted", len(used), "longest source overlap", longest, dict(counts))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
