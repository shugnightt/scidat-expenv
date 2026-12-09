"""Freeze one achieved perturbation density using a preselected RU/EN paired panel."""
import argparse
import json
import re
from pathlib import Path

from pipeline.io import canonical, hexdigest, save
from .dictionaries import FILES, checked, lookup
from .lexical import GRAMMAR, inventory


def density_grid(panel):
    pairs = {}
    for row in panel:
        lang, origin, sid = row["lang"], row["origin"], row["source_id"]
        if (lang not in ("ru", "en") or origin not in ("human", "generated") or not sid
                or not re.fullmatch(r"[a-f0-9]{64}", row["text_sha256"])
                or type(row["N"]) is not int or type(row["A"]) is not int or not 0 <= row["A"] <= row["N"]):
            raise ValueError("Invalid dose calibration document")
        pair = pairs.setdefault((lang, sid), {})
        if origin in pair:
            raise ValueError("Duplicate dose calibration document")
        pair[origin] = row
    if {lang for lang, sid in pairs} != {"ru", "en"} or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Dose calibration requires both origins of every pair in both languages")
    totals = {lang: sum(l == lang for l, _ in pairs) for lang in ("ru", "en")}
    grid, selected = [], None
    for d in range(1, 701):
        counts = dict.fromkeys(totals, 0)
        for (lang, sid), pair in pairs.items():
            if all(1 <= (d*r["N"]+500)//1000 <= r["A"] for r in pair.values()):
                counts[lang] += 1
        feasible = all(10*counts[l] >= 9*n for l, n in totals.items())
        grid.append({"D": d, "eligible_pairs": counts, "meets_minimum": feasible})
        if feasible:
            selected = d
    return selected, totals, grid


def calibration(panel, synthetic=False):
    selected, totals, grid = density_grid(panel)
    record = {"schema": 1, "grammar": GRAMMAR, "synthetic": synthetic,
              "dictionaries": {} if synthetic else {k: v[2] for k, v in FILES.items()},
              "panel": panel, "pairs": totals, "grid": grid, "D": selected,
              "status": "unattainable" if selected is None else "frozen"}
    return {**record, "sha256": hexdigest(canonical(record))}


def verify_calibration(record, synthetic=False):
    expected = calibration(record["panel"], synthetic)
    if expected != record:
        raise ValueError("Dose calibration checksum, resources or feasibility grid differs")
    return record["D"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, help="Frozen JSONL: id, origin, lang, text, text_sha256")
    parser.add_argument("--config", type=Path, required=True, help="Write an experiment config override")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    panel, dictionaries = [], {}
    for line in args.panel.read_text("utf-8").splitlines():
        row = json.loads(line)
        text, lang = row["text"], row["lang"]
        if hexdigest(text.encode()) != row["text_sha256"]:
            raise ValueError("Calibration text does not match the preselected SHA-256")
        if lang not in dictionaries:
            dictionaries[lang] = (lambda w: (w+"x",)) if args.synthetic else lookup(lang, checked(lang))
        spans, available = inventory(text, dictionaries[lang])
        panel.append({**{k: row[k] for k in ("source_id", "origin", "lang", "text_sha256")},
                      "N": len(spans), "A": len(available)})
    panel.sort(key=lambda r: (r["lang"], r["source_id"], r["origin"]))
    record = calibration(panel, args.synthetic)
    save(args.config, {"transforms": {"dose_calibration": record}})


if __name__ == "__main__":
    main()
