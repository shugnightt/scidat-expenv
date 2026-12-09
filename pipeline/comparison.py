"""Compare two frozen prompt iterations on identical sources and histogram edges."""
import csv
from difflib import unified_diff
import tempfile
from html import escape
from pathlib import Path

from .analysis import DIVERGENCES, HIST_FIELDS, METRICS, balance, bin_edges, finite, length_strata, summarize, validate_settings
from .frozen_profiles import MEMBER_FIELDS, frozen_profile_tables, load_profiles
from .io import canonical, filehash, hexdigest, identifier, read, save, table, write_bytes


def read_table(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or not required <= set(reader.fieldnames):
            raise ValueError(f"Invalid CSV header in {path.name}")
        return list(reader)


def comparison_input(path):
    conditions = read(path / "conditions.json")
    cohort_rows = read(path / "cohort.json")
    cohort = {m["source_id"]: m for m in cohort_rows}
    if len(cohort) != len(cohort_rows):
        raise ValueError("Duplicate source in cohort")
    member_rows = read_table(path / "tables/memberships.csv", {"source_id", "lang", "status", "reason"})
    members = {m["source_id"]: m for m in member_rows}
    if set(members) != set(cohort) or len(members) != len(member_rows):
        raise ValueError("Membership IDs disagree with the corpus")
    docs = read_table(path / "tables/documents.csv", {"source_id", "origin", "lang", "text_sha256",
                      "status", "measurement_signature", *METRICS})
    pairs, signatures = {}, set()
    for row in docs:
        sid, origin = row["source_id"], row["origin"]
        if sid not in cohort or origin not in ("human", "generated") or (sid, origin) in pairs:
            raise ValueError("Duplicate or unknown document in comparison")
        source = cohort[sid]
        expected = source["source_sha256" if origin == "human" else "article_sha256"]
        if row["text_sha256"] != expected or row["lang"] != source["lang"]:
            raise ValueError(f"Comparison document hash or language differs for {sid}/{origin}")
        signatures.add(row["measurement_signature"])
        if row["status"] not in ("ok", "invalid") or not row["measurement_signature"]:
            raise ValueError(f"Missing comparison method or invalid status for {sid}/{origin}")
        obs = {m: float(row[m]) if row[m] else None for m in METRICS}
        if any(v is not None and not finite(v) for v in obs.values()):
            raise ValueError(f"Non-finite comparison observation for {sid}/{origin}")
        if row["status"] == "ok" and any(obs[k] is None for k in ("tts", "perturbation", "shuffle")):
            raise ValueError(f"Missing comparison observation for {sid}/{origin}")
        pairs[sid, origin] = {**obs, "status": row["status"]}
    if len(signatures) > 1:
        raise ValueError("Incompatible measurement signatures in document table")
    for sid, member in members.items():
        if (member["lang"] != cohort[sid]["lang"] or member["status"] not in ("ok", "excluded")
                or (member["status"] == "excluded") != bool(member["reason"])):
            raise ValueError(f"Invalid stored membership for {sid}")
        if member["status"] == "ok" and (cohort[sid]["status"] != "ok" or any(
            pairs.get((sid, origin), {}).get("status") != "ok" for origin in ("human", "generated")
        )):
            raise ValueError(f"Incomplete comparison pair {sid}")
    signature = next(iter(signatures), None)
    inputs = {name: filehash(path / name) for name in ("conditions.json", "cohort.json",
              "tables/memberships.csv", "tables/documents.csv")}
    prompt_source = path / "generation/snapshot.json"
    prompt_pair = None
    if prompt_source.is_file():
        inputs["generation/snapshot.json"] = filehash(prompt_source)
        prompt_pair = read(prompt_source)["record"]["pair"]
    return conditions, members, cohort, pairs, signature, inputs, prompt_pair


def comparable_method(conditions, result):
    # Aggregation-only variants copy the parent's measurements. The code that
    # packaged the variant may differ from the code that transformed its texts.
    seen = set()
    while conditions.get("operation") == "reaggregate":
        parent = identifier(conditions["parent_run_id"])
        path = result / "provenance" / parent / "conditions.json"
        if parent in seen or filehash(path) != conditions["parent_conditions_sha256"]:
            raise ValueError("Invalid reaggregation method lineage")
        seen.add(parent)
        conditions = read(path)
    return {"synthetic": conditions["synthetic"], "measurement": conditions["settings"]["measurement"],
            "transforms": conditions["settings"]["transforms"], "sbd": conditions.get("sbd"),
            "lexicons": conditions.get("lexicons"), "transform_code": {
                k: v for k, v in conditions["implementation"].items() if k.startswith("transforms/")}}


def render_comparison(path):
    result = read(path / "comparison.json")
    decisions = read_table(path / "memberships.csv", {"source_id", "status", "reason", "left_reason", "right_reason"})
    cells = []
    fields = ("n_pairs", *DIVERGENCES)
    for row in result["summary"]:
        values = ["—" if row[k] is None else format(row[k], ".6g") for k in fields]
        cells.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in [row["run_id"], row["scope"], *values]) + "</tr>")
    removed = []
    for member in decisions:
        if member["status"] != "ok":
            why = " · ".join(filter(None, (member["reason"], member["left_reason"], member["right_reason"])))
            removed.append(f"<li>{escape(member['source_id'])} — {escape(why)}</li>")
    header = "".join(f"<th>{k}</th>" for k in ("Запуск", "Срез", "Пар", *DIVERGENCES))
    differences = []
    for stage, change in result["prompt_diff"].items():
        differences.append(f"<details><summary>{escape(stage)}</summary><pre>{escape(change)}</pre></details>")
    for field, change in result["generation_changes"].items():
        differences.append(f"<p>{escape(field)} — {escape(str(change['left']))} → {escape(str(change['right']))}</p>")
    changes = "".join(differences)
    if any(p["prompt_pair"] is None for p in result["parents"]):
        changes += "<p>Для одного из запусков недоступен снимок шаблонов.</p>"
    elif not changes:
        changes = "<p>Сохранённые шаблоны и параметры генерации совпадают.</p>"
    controls_html = ""
    if "profile_summary" in result:
        controls = []
        for row in result["profile_summary"]:
            nums = [format(row[k], ".6g") if row[k] is not None else "—"
                    for k in ("mean_h", "mean_g", "delta_shift", "paired_kl", "index_kl")]
            values = [row["control"], row["run_id"], row["profile"], row["metric"], row["scope"],
                      str(row["n_pairs"]), *nums, row["reason"] or row["status"]]
            controls.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>")
        controls_html = """<h2>Параллельные профили на замороженных статьях</h2>
<p>Для каждого контроля и каждой метрики все измеренные варианты используют одни и те же пары.
Основной профиль каждого родителя рассчитан повторно на этом составе.
Статус not_measured означает, что родительский архив не содержит наблюдений этого профиля.</p>
<p><a href="profile-summary.csv">Оценки, знаменатели и статусы</a> ·
<a href="profile-memberships.csv">Пары и причины потерь</a> ·
<a href="profile-alignments.json">Индексные выравнивания</a></p>
<table><thead><tr><th>Контроль</th><th>Запуск</th><th>Профиль</th><th>Наблюдение</th><th>Срез</th>
<th>Пар</th><th>Среднее H</th><th>Среднее G</th><th>Δ shift</th><th>Парная KL</th><th>Индексная KL</th>
<th>Статус / причина</th></tr></thead><tbody>""" + "".join(controls) + "</tbody></table>"
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Сравнение итераций SciDat</title>
<style>body{{font:16px/1.5 system-ui;margin:2rem}}table{{border-collapse:collapse}}th,td{{padding:.4rem;border:1px solid #ccc}}</style>
<h1>Сравнение итераций SciDat</h1><p>Обе итерации рассчитаны на общих исходниках с одинаковыми границами корзин в каждом срезе.</p>
<table><thead><tr>{header}</tr></thead><tbody>{''.join(cells)}</tbody></table>
{controls_html}
<h2>Условия генерации</h2>{changes}
<h2>Исключённые исходники</h2><ul>{''.join(removed)}</ul><p><a href="comparison.json">Машинный результат и условия</a> ·
<a href="histogram.csv">Границы и частоты</a> · <a href="memberships.csv">Состав выборок</a></p></html>"""
    write_bytes(path / "report.html", html.encode())


def compare(left_result, right_result, destination, config=None, *, frozen_methods=False):
    """Publish an independent comparison, leaving both parent results untouched."""
    left, right, dest = (Path(p).resolve() for p in (left_result, right_result, destination))
    if dest.exists() or any(dest.is_relative_to(p) for p in (left, right)):
        raise ValueError("Comparison requires a new destination outside both inputs")
    a, ma, ca, pa, sa, ha, ta = comparison_input(left)
    b, mb, cb, pb, sb, hb, tb = comparison_input(right)
    if a["run_id"] == b["run_id"]:
        raise ValueError("The two iterations must have distinct run IDs")
    method = comparable_method(a, left)
    right_method = comparable_method(b, right)
    if not frozen_methods and ((sa and sb and sa != sb) or method != right_method):
        raise ValueError("Measurement or transform methods differ; remeasure both stored corpora with the same method")
    if frozen_methods:
        identity = ("lang", "source_sha256", "article_sha256")
        if ca.keys() != cb.keys() or any(
                any(ca[sid].get(k) != cb[sid].get(k) for k in identity) for sid in ca):
            raise ValueError("Frozen method control requires the same source IDs and both article hashes")
    default = a["settings"]["analysis"]
    if not frozen_methods and config is None and default != b["settings"]["analysis"]:
        raise ValueError("Supply common analysis settings for runs with different histogram settings")
    overrides = config.get("analysis", config) if config is not None else {}
    if set(overrides) - set(default) or (config and "analysis" in config and set(config) != {"analysis"}):
        raise ValueError("Comparison accepts only histogram and smoothing settings")
    cfg = {**(b["settings"]["analysis"] if frozen_methods else default), **overrides}
    validate_settings(cfg)
    rows = []
    for sid in sorted(ma.keys() | mb.keys()):
        m, n = ma.get(sid), mb.get(sid)
        source = ca[sid] if sid in ca else cb[sid]
        reason = None
        if m is None or n is None:
            reason = "missing_source_left" if m is None else "missing_source_right"
        elif ca[sid]["source_sha256"] != cb[sid]["source_sha256"] or m["lang"] != n["lang"]:
            reason = "source_identity_mismatch"
        elif m["status"] != "ok" or n["status"] != "ok":
            reason = "not_selected_in_both"
        rows.append({"source_id": sid, "lang": source["lang"], "source_chars": source["source_chars"],
                     "left_source_sha256": ca.get(sid, {}).get("source_sha256"),
                     "right_source_sha256": cb.get(sid, {}).get("source_sha256"),
                     "left_article_sha256": ca.get(sid, {}).get("article_sha256"),
                     "right_article_sha256": cb.get(sid, {}).get("article_sha256"),
                     "left_status": m["status"] if m else "absent", "left_reason": m["reason"] if m else None,
                     "right_status": n["status"] if n else "absent", "right_reason": n["reason"] if n else None,
                     "status": "excluded" if reason else "ok", "reason": reason,
                     "quintile": int(m["quintile"]) if m and m.get("quintile") else None,
                     "rank_sha256": hexdigest(("scidat.balance.v1:42:" + sid).encode())})
    common = {m["source_id"]: m for m in rows if m["status"] == "ok"}
    if any(row["quintile"] is None for row in common.values()):
        strata, _ = length_strata(ca, {})
        for sid, row in common.items():
            row["quintile"] = strata[sid]
    balance(rows)
    summary, histograms = [], []
    for scope in ("ALL", "RU", "EN"):
        ids = [m["source_id"] for m in rows if m["status"] == "ok" and (scope == "ALL" or m["lang"].upper() == scope)]
        values = [p[sid, origin]["tts"] for p in (pa, pb) for sid in ids for origin in ("human", "generated")]
        edges = bin_edges(values, cfg["bins"]) if values else None
        for cond, cohort, pairs in ((a, ca, pa), (b, cb, pb)):
            members = []
            for row in rows:
                item = cohort.get(row["source_id"], {})
                ratio = item["generated_chars"]/item["source_chars"] if item.get("article_sha256") and item.get("source_chars") else None
                members.append({**row, "length_ratio": ratio})
            record, histogram = summarize(scope, members, pairs, cfg, edges=edges)
            summary.append({"run_id": cond["run_id"], **record})
            histograms.extend({"run_id": cond["run_id"], **h} for h in histogram)
    parents = [{"run_id": c["run_id"], "git_head": c.get("git_head"), "inputs": hashes,
                "prompt_pair": pair, "generation_settings": c["settings"]["generation"]}
               for c, hashes, pair in ((a, ha, ta), (b, hb, tb))]
    prompt_diff = {}
    if ta is not None and tb is not None:
        for stage in ("summary", "article"):
            for field in ("system", "text"):
                first = ta[stage][field].split("\n")
                second = tb[stage][field].split("\n")
                if first != second:
                    prompt_diff[f"{stage}.{field}"] = "\n".join(unified_diff(
                        first, second, fromfile=a["run_id"], tofile=b["run_id"], lineterm=""))
    left_gen, right_gen = (c["settings"]["generation"] for c in (a, b))
    changes = {k: {"left": left_gen.get(k), "right": right_gen.get(k)}
               for k in sorted(left_gen.keys() | right_gen.keys()) if left_gen.get(k) != right_gen.get(k)}
    result = {"schema_version": 1, "parents": parents, "analysis": cfg, "measurement_signature": sa or sb,
              "prompt_diff": prompt_diff, "generation_changes": changes,
              "method_sha256": hexdigest(canonical(method)), "summary": summary,
              "membership_rule": "intersection of both selected cohorts, rebalanced by left input length quintiles"}
    if frozen_methods:
        profiles, ids = {}, {}
        for side, parent, path, cohort, pairs, sig in (
                ("left", parents[0], left, ca, pa, sa), ("right", parents[1], right, cb, pb, sb)):
            profiles[side], info = load_profiles(path, cohort, pairs, sig)
            parent["shift_observations"] = info
            if info["measurements_sha256"]:
                parent["inputs"]["measurements.json"] = info["measurements_sha256"]
            ids[side] = parent["run_id"]
        controls, profile_members, schedules = frozen_profile_tables(rows, profiles, ids, cfg["shuffle_epsilon"])
        result.update(operation="frozen_method_control", measurement_signature=None,
                      measurement_signatures=[sa,sb], method_hashes=[hexdigest(canonical(m)) for m in (method,right_method)],
                      official_summaries=[read(p/"tables/summary.json") for p in (left,right)],
                      profile_summary=controls,
                      profile_membership_rule="per control and metric: shared official pairs with observations in both"
                                              " main profiles and every recorded control, rebalanced by source quintile",
                      analysis_rule="common grid; both alpha columns computed on the same counts")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        save(stage / "comparison.json", result)
        table(stage / "summary.csv", summary[0], summary)
        table(stage / "histogram.csv", ("run_id", *HIST_FIELDS), histograms)
        table(stage / "memberships.csv", rows[0] if rows else (
              "source_id", "status", "reason", "left_status", "left_reason", "right_status", "right_reason"), rows)
        if frozen_methods:
            table(stage / "profile-summary.csv", controls[0], controls)
            table(stage / "profile-memberships.csv", MEMBER_FIELDS, profile_members)
            save(stage / "profile-alignments.json", schedules)
        render_comparison(stage)
        stage.rename(dest)
    return {"comparison": str(dest), "parents": [a["run_id"], b["run_id"]], "n_pairs": summary[0]["n_pairs"]}
