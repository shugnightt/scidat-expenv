"""Pair each control with the main observation on the same balanced document identities."""
import numpy as np

from measurement.statistics import delta_shift, index_shuffle
from .analysis import balance, divergence
from .io import save, table


def summarize_shifts(selected, values, field, epsilon):
    """Recalculate a shift statistic on the specified paired document identities."""
    h, g = (np.array([values[m["source_id"], origin] for m in selected], dtype=float)
            for origin in ("human", "generated"))
    n = len(selected)
    row = dict(n_pairs=n, mean_h=float(h.mean()) if n else None, mean_g=float(g.mean()) if n else None,
               delta_shift=None, delta_shift_limit=None, paired_kl=None, index_kl=None,
               order_p025=None, order_p975=None, reason=None)
    schedule = None
    if n < 2:
        row["reason"] = "fewer_than_two_pairs"
    elif field == "perturbation":
        row["delta_shift"], row["reason"], row["delta_shift_limit"] = delta_shift(row["mean_h"], row["mean_g"])
    elif field == "shuffle":
        schedule = index_shuffle([dict(source_id=m["source_id"], lang=m["lang"], origin=o,
                                       shuffle=values[m["source_id"], o])
                                  for m in selected for o in ("human", "generated")], epsilon=epsilon)
        row.update(index_kl=schedule["value"], order_p025=schedule["low"],
                   order_p975=schedule["high"], reason=schedule["reason"])
        if min(h.sum(), g.sum()) > 0:
            x, y = h + epsilon, g + epsilon
            row["paired_kl"] = divergence(x / x.sum(), y / y.sum())
    else:
        raise ValueError(f"Unknown shift metric {field}")
    return row, schedule


def profile_tables(out, memberships, pairs, config, profile_ids):
    results, ledger, schedules = [], [], {}
    for profile in profile_ids:
        for field in ("perturbation", "shuffle"):
            if profile == "fixed_density" and field == "shuffle":
                continue
            members = []
            values = {}
            for member in memberships:
                sid = member["source_id"]
                item = dict(member)
                for origin in ("human", "generated"):
                    row = pairs.get((sid, origin), {})
                    control = row.get("shift_profiles", {}).get(profile, row if profile == "main" else {})
                    pair = (row.get(field), control.get(field))
                    values[sid, origin] = pair
                    if None in pair and item["status"] == "ok":
                        item.update(status="excluded", reason=f"{origin}: " + (
                            " | ".join(control.get("reasons", [])) or "missing_profile_observation"))
                members.append(item)
            balance(members)
            ledger.extend(dict(profile=profile, metric=field, source_id=m["source_id"], lang=m["lang"],
                               status=m["status"], reason=m["reason"], quintile=m["quintile"]) for m in members)
            for scope in ("ALL", "RU", "EN"):
                selected = [m for m in members if m["status"] == "ok" and scope in ("ALL", m["lang"].upper())]
                for index, name in enumerate(("main_on_common", profile)):
                    if profile == "main" and index == 0:
                        continue
                    observation = {key: pair[index] for key, pair in values.items()}
                    row, schedule = summarize_shifts(selected, observation, field, config["shuffle_epsilon"])
                    if schedule is not None:
                        schedules["/".join((profile, name, scope))] = schedule
                    results.append(dict(control=profile, profile=name, metric=field, scope=scope, **row))
    save(out / "profile-summary.json", results)
    table(out / "profile-summary.csv", results[0], results)
    save(out / "profile-alignments.json", schedules)
    table(out / "profile-memberships.csv",
          ("profile","metric","source_id","lang","status","reason","quintile"), ledger)
