"""Describe achieved word dose and E5 response from measured, frozen observations."""
from collections import defaultdict
import csv
from html import escape
import statistics

from .io import read, save, table, write_bytes


ORIGINS = ("human","generated")
PROFILES = ("main","standard_512","prefix_content","fixed_density")
DOC_FIELDS = ("source_id","lang","quintile","origin","text_sha256","profile","common_pair","original_chars",
              "N","A","k","A_over_N","k_over_N","k_over_A","n_tokens","tokens_covered","tokens_truncated",
              "transformed_sha256","shift","reason")


def _mean(values):
    observed = [v for v in values if v is not None]
    return statistics.fmean(observed) if observed else None


def _render(report):
    def number(x):
        return "—" if x is None else format(x,".5g")
    head = ("Профиль","Язык","Квинтиль исходника","Класс","Документов","A/N","k/N",
            "Кодировано / исходных токенов","Средний сдвиг E5")
    body = []
    for r in report["groups"]:
        cells = (r["profile"],r["lang"],r["quintile"],r["origin"],r["n_documents"],
                 number(r["average_coverage"]),number(r["average_dose"]),number(r["token_coverage"]),
                 number(r["mean_shift"]))
        body.append("<tr>"+"".join("<td>"+escape(str(cell))+"</td>" for cell in cells)+"</tr>")
    panel = report["calibration"]
    status = {"not_calibrated":"Панель для выбора дозы отсутствует.",
              "unattainable":"Единая доза на калибровочной панели недостижима.",
              "frozen":f"Выбрана плотность {panel.get('D')} замен на 1 000 слов."}[panel["status"]]
    controls = []
    for row in report["density_comparison"]:
        controls.append("<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in (
            row["scope"],row["n_pairs"],number(row["delta_main"]),number(row["delta_fixed"]),
            number(row["change_in_absolute_delta"])))+"</tr>")
    return ("<!doctype html><html lang='ru'><meta charset='utf-8'><title>Словарная доза и сдвиг E5</title>"
            "<style>body{font:16px/1.5 system-ui;max-width:90rem;margin:2rem auto;padding:0 1rem}"
            "table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;"
            "padding:.3rem .6rem;border-bottom:1px solid #ccc}th{background:#edf1f0}</style>"
            "<h1>Словарная доза и сдвиг E5</h1><p>"+status+"</p>"
            "<p>A/N показывает долю пригодных слов. k/N показывает долю изменённых слов в полном тексте. "
            "В таблице приведены средние документных долей на общем сбалансированном составе контроля и "
            "основного профиля. Охват E5 рассчитан по сумме использованных и исходных содержательных токенов. "
            "Сдвиг характеризует реакцию энкодера на подстановку. Сохранение смысла требует слепой проверки в контексте.</p>"
            "<h2>Сравнение на одинаковой достижимой дозе</h2><table><tr>"
            "<th>Срез</th><th>Пар</th><th>Основной Δ</th><th>Δ при фиксированной дозе</th>"
            "<th>Изменение |Δ|</th></tr>"+"".join(controls)+"</table><h2>Состав и сдвиги</h2><table><tr>"
            +"".join("<th>"+label+"</th>" for label in head)+"</tr>"+"".join(body)
            +"</table><p><a href='dose-analysis.json'>Машинная сводка</a> · "
            "<a href='dose-documents.csv'>Ведомость всех измеренных текстов и пропусков</a></p></html>")


def dose_report(out, memberships, pairs, config):
    selected = set(config.get("measurement",{}).get("shift_profiles",["main"]))
    profiles = [p for p in PROFILES if p in selected]
    with (out/"profile-memberships.csv").open(encoding="utf-8",newline="") as stream:
        included = {(r["profile"],r["source_id"]) for r in csv.DictReader(stream)
                    if r["metric"]=="perturbation" and r["status"]=="ok"}
    documents, by_group = [], defaultdict(list)
    for m in memberships:
        sid = m["source_id"]
        for origin in ORIGINS:
            row = pairs.get((sid,origin))
            if row is None:
                continue
            for name in profiles:
                control = row.get("shift_profiles",{}).get(name,row if name=="main" else {})
                trace = row.get("fixed_density_trace" if name=="fixed_density" else "perturbation_trace",{})
                coverage = control.get("e5_coverage",{})
                encoding = coverage.get("original",{})
                changed = coverage.get("fixed_perturbed" if name=="fixed_density" else "perturbed",{})
                shift = control.get("perturbation")
                reason = next((r.partition(":")[2] for r in control.get("reasons",[]) if r.startswith("perturbation:")),None)
                observation = {"source_id":sid,"lang":m["lang"],"quintile":m["quintile"],"origin":origin,
                               "original_chars":m["source_chars" if origin=="human" else "generated_chars"],
                               "text_sha256":row["text_sha256"],"profile":name,"common_pair":(name,sid) in included,
                               **{k:trace.get(k) for k in ("N","A","k","A_over_N","k_over_A","k_over_N")},
                               "n_tokens":encoding.get("n_tokens"),"tokens_covered":encoding.get("tokens_covered"),
                               "tokens_truncated":encoding.get("truncated_tokens"),
                               "transformed_sha256":changed.get("input_sha256"),"shift":shift,
                               "reason":reason if shift is not None or reason else "no_profile_measurement"}
                documents.append(observation)
                if observation["common_pair"]:
                    for lang in ("ALL",m["lang"]):
                        for q in ("ALL",str(m["quintile"])):
                            by_group[name,lang,q,origin].append(observation)
    groups = []
    for (name,lang,q,origin),obs in sorted(by_group.items()):
        used = sum(r["tokens_covered"] or 0 for r in obs)
        total = sum(r["n_tokens"] or 0 for r in obs)
        groups.append({"profile":name,"lang":lang,"quintile":q,"origin":origin,"n_documents":len(obs),
                       "average_coverage":_mean(r["A_over_N"] for r in obs),
                       "average_dose":_mean(r["k_over_N"] for r in obs),
                       "mean_shift":_mean(r["shift"] for r in obs), "tokens_used":used,"tokens_total":total,
                       "token_coverage":used/total if total else None})
    controls = []
    summaries = read(out/"profile-summary.json")
    for scope in ("ALL","RU","EN"):
        subset = {r["profile"]:r for r in summaries if r["control"]=="fixed_density"
                  and r["metric"]=="perturbation" and r["scope"]==scope}
        base = subset.get("main_on_common",{})
        fixed = subset.get("fixed_density",{})
        d0,d1 = base.get("delta_shift"),fixed.get("delta_shift")
        controls.append({"scope":scope,"n_pairs":fixed.get("n_pairs",0),"delta_main":d0,"delta_fixed":d1,
                         "change_in_absolute_delta":abs(d1)-abs(d0) if d0 is not None and d1 is not None else None,
                         "reason":fixed.get("reason") if fixed else "profile_not_requested"})
    panel = config.get("transforms",{}).get("dose_calibration")
    calibration = {k:panel[k] for k in ("status","D","sha256")} if panel else {"status":"not_calibrated","D":None}
    report = {"schema":1,"calibration":calibration,"n_measured_documents":len(pairs),
              "n_official_pairs":sum(m["status"]=="ok" for m in memberships),
              "groups":groups,"density_comparison":controls,"semantic_control":"requires_blind_contextual_review"}
    save(out/"dose-analysis.json",report)
    table(out/"dose-documents.csv",DOC_FIELDS,documents)
    write_bytes(out/"dose-report.html",_render(read(out/"dose-analysis.json")).encode("utf-8"))
