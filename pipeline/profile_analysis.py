"""Pair each control with the main observation on the same balanced document identities."""
import math
import numpy as np

from measurement.statistics import index_shuffle
from .analysis import balance, divergence
from .io import save, table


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
                    shifts = [[values[m["source_id"], origin][index] for m in selected]
                              for origin in ("human", "generated")]
                    h, g = (np.array(s, dtype=float) for s in shifts)
                    n = len(h)
                    row = dict(control=profile, profile=name, metric=field, scope=scope, n_pairs=n,
                               mean_h=float(h.mean()) if n else None, mean_g=float(g.mean()) if n else None,
                               delta_shift=None, paired_kl=None, index_kl=None, order_p025=None, order_p975=None,
                               reason=None)
                    if n < 2:
                        row["reason"] = "fewer_than_two_pairs"
                    elif field == "perturbation":
                        if min(row["mean_h"], row["mean_g"]) > 0:
                            row["delta_shift"] = math.log(row["mean_h"]) - math.log(row["mean_g"])
                        else:
                            row["reason"] = "nonpositive_mean_perturbation"
                    else:
                        idx = index_shuffle([dict(source_id=m["source_id"], lang=m["lang"], origin=o,
                                                  shuffle=values[m["source_id"], o][index])
                                             for m in selected for o in ("human", "generated")],
                                            epsilon=config["shuffle_epsilon"])
                        schedules["/".join((profile, name, scope))] = idx
                        row.update(index_kl=idx["value"], order_p025=idx["low"],
                                   order_p975=idx["high"], reason=idx["reason"])
                        if min(h.sum(), g.sum()) > 0:
                            x, y = h+config["shuffle_epsilon"], g+config["shuffle_epsilon"]
                            row["paired_kl"] = divergence(x/x.sum(), y/y.sum())
                    results.append(row)
    save(out / "profile-summary.json", results)
    table(out / "profile-summary.csv", results[0], results)
    save(out / "profile-alignments.json", schedules)
    table(out / "profile-memberships.csv",
          ("profile","metric","source_id","lang","status","reason","quintile"), ledger)
