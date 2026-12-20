"""Compare saved shift observations from both generations of the paired archive."""
import json

from measurement.profiles import SHIFT_PROFILES
from .analysis import balance, finite
from .io import filehash
from .profile_analysis import summarize_shifts


ORIGINS = ("human", "generated")
SIDES = ("left", "right")
FIELDS = ("perturbation", "shuffle")
MEMBER_FIELDS = ("control", "metric", "source_id", "lang", "quintile", "status", "reason")


def measurement_rows(path):
    """Scan a frozen JSON array with memory bounded by the largest document record."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as stream:
        buf = ""

        def next_token():
            nonlocal buf
            buf = buf.lstrip()
            while not buf:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    return ""
                buf = chunk.lstrip()
            return buf[0]

        if next_token() != "[":
            raise ValueError(f"Expected a measurement array in {path}")
        buf = buf[1:]
        if next_token() != "]":
            while True:
                if next_token() != "{":
                    raise ValueError(f"Expected a measurement object in {path}")
                while True:
                    try:
                        obj, end = decoder.raw_decode(buf)
                        break
                    except json.JSONDecodeError:
                        chunk = stream.read(max(1024 * 1024, len(buf)))
                        if not chunk:
                            raise
                        buf += chunk
                buf = buf[end:]
                yield obj
                mark = next_token()
                if mark == "]":
                    break
                if mark != ",":
                    raise ValueError(f"Missing measurement separator in {path}")
                buf = buf[1:]
        buf = buf[1:]
        if next_token():
            raise ValueError(f"Data after measurement array in {path}")


def load_profiles(path, cohort, documents, signature):
    observations = {"main": {key: {k: row[k] for k in FIELDS} for key, row in documents.items()}}
    operators = {}
    source = path / "measurements.json"
    info = {"format": "main_document_table", "measurements_sha256": None, "operators": operators}
    if not source.is_file():
        return observations, info
    info["format"] = "legacy_main_measurements"
    info["measurements_sha256"] = filehash(source)
    seen = set()
    for row in measurement_rows(source):
        key = sid, origin = row["source_id"], row["origin"]
        if key in seen or key not in documents:
            raise ValueError(f"Duplicate or unknown saved profile document {key}")
        seen.add(key)
        expected = cohort[sid]["source_sha256" if origin == "human" else "article_sha256"]
        if (row["text_sha256"] != expected or row["lang"] != cohort[sid]["lang"]
                or row["measurement_signature"] != signature or row["status"] != documents[key]["status"]
                or any(row.get(k) != documents[key][k] for k in FIELDS)):
            raise ValueError(f"Saved measurement and document table disagree for {key}")
        for name, control in row.get("shift_profiles", {}).items():
            if name not in SHIFT_PROFILES or not isinstance(control, dict):
                raise ValueError(f"Unknown or malformed saved shift profile {name}")
            info["format"] = "named_shift_profiles"
            definition = {k: control.get(k) for k in ("encoder", "lexical_operator", "sentence_operator")}
            if name in operators and definition != operators[name]:
                raise ValueError(f"Inconsistent shift operators in {name}")
            operators[name] = definition
            if name == "main" and any(control.get(k) != documents[key][k] for k in FIELDS):
                raise ValueError(f"Named main profile and original observations disagree for {key}")
            entry = {k: control[k] for k in FIELDS if k in control}
            if any(v is not None and (not finite(v) or not 0 <= v <= 2) for v in entry.values()):
                raise ValueError(f"Invalid saved shift value for {key}/{name}")
            observations.setdefault(name, {})[key] = {**entry, "reasons": control.get("reasons", [])}
    if seen != documents.keys():
        raise ValueError("Saved profile documents do not cover the document table")
    return observations, info


def contrast_members(memberships, field, series):
    """Intersect observed methods on both articles, leaving unrecorded methods explicitly absent."""
    members = []
    for original in memberships:
        item = dict(original)
        if item["status"] == "ok":
            missing = []
            for (side, name), data in series.items():
                for origin in ORIGINS:
                    row = data.get((item["source_id"], origin), {})
                    if row.get(field) is None:
                        detail = [s for s in row.get("reasons", []) if s.startswith(field + ":")]
                        missing.append(f"{side}/{name}/{origin}: " + (" | ".join(detail) or "missing_profile_observation"))
            if missing:
                item.update(status="excluded", reason=" | ".join(missing))
        members.append(item)
    balance(members)
    return members


def frozen_profile_tables(memberships, inputs, run_ids, epsilon):
    results, ledger, schedules = [], [], {}
    for control, (_, _, sentence_operator) in SHIFT_PROFILES.items():
        for field in FIELDS:
            if field == "shuffle" and sentence_operator is None:
                continue
            labels = [(side, name) for side in SIDES for name in dict.fromkeys(("main", control))]
            series = {(side, name): inputs[side][name] for side, name in labels if name in inputs[side]
                      and (name == "main" or any(field in doc for doc in inputs[side][name].values()))}
            any_control = any(name == control for _, name in series)
            if not any_control:
                labels = [(side, control) for side in SIDES]
            members = contrast_members(memberships, field, series) if any_control else [
                {**m, "status": "excluded", "reason": m["reason"] or "profile_not_recorded_in_either_parent"}
                for m in memberships]
            ledger.extend({**{k: m[k] for k in MEMBER_FIELDS if k in m}, "control": control, "metric": field}
                          for m in members)
            for side, name in labels:
                recorded = (side, name) in series
                values = {key: row.get(field) for key, row in series.get((side, name), {}).items()}
                for scope in ("ALL", "RU", "EN"):
                    selected = [m for m in members if recorded and m["status"] == "ok"
                                and scope in ("ALL", m["lang"].upper())]
                    row, schedule = summarize_shifts(selected, values, field, epsilon)
                    if not recorded:
                        row["reason"] = "profile_not_recorded_in_parent"
                    if schedule is not None:
                        schedules["/".join((control, side, name, scope))] = schedule
                    status = ("not_measured" if not recorded else "undefined" if row["reason"] else "ok")
                    results.append(dict(control=control, side=side, run_id=run_ids[side], profile=name, metric=field,
                                        scope=scope, status=status, **row))
    return results, ledger, schedules
