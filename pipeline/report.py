"""Render only persisted machine results, including empirical histogram counts."""
import csv
from html import escape
from .io import read, write_bytes

LABELS = {
    "scope": "Срез", "n_pairs": "Пар", "kltts": "KL TTS",
    "kl_h_to_g": "KL H→G", "kl_g_to_h": "KL G→H", "kl_sum": "ΣKL", "jsd": "JSD",
    "delta_shift": "Δshift", "klshuffle": "KL shuffle"
}


def value(x):
    if x is None:
        return "—"
    return escape(f"{x:.5g}" if isinstance(x, float) else str(x))


def render(path):
    results = read(path / "tables/summary.json")
    cohort = read(path / "cohort.json")
    conditions = read(path / "conditions.json")
    with (path / "tables/histogram.csv").open(encoding="utf-8-sig", newline="") as f:
        hist = list(csv.DictReader(f))
    chart_name = "tts-distributions.svg"
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "scidat-tts"
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, scope in zip(axes, ["ALL", "RU", "EN"]):
        rows = [r for r in hist if r["scope"] == scope]
        ax.set_title(scope)
        if rows:
            edges = [float(r["left"]) for r in rows] + [float(rows[-1]["right"])]
            for group, label, color in (("human", "Исходные", "#1f675a"), ("generated", "Генерации", "#b85631")):
                ax.stairs([int(r[group + "_count"]) for r in rows], edges, label=label, color=color, linewidth=2)
            ax.legend(fontsize=8)
        ax.set_xlabel("Среднее TTS статьи")
        ax.set_ylabel("Статей")
    fig.savefig(path / chart_name, format="svg", metadata={"Date": None})
    plt.close(fig)
    heads = "".join("<th>" + escape(v) + "</th>" for v in LABELS.values())
    rows = "".join("<tr>" + "".join("<td>" + value(r[k]) + "</td>" for k in LABELS) + "</tr>" for r in results)
    reasons = {}
    for row in cohort:
        if row["status"] != "ok":
            key = row.get("reason") or row["status"]
            reasons[key] = 1 + reasons.get(key, 0)
    exclusions = "".join(f"<li>{escape(k)} · {v}</li>" for k, v in sorted(reasons.items()))
    with (path / "tables/memberships.csv").open(encoding="utf-8", newline="") as stream:
        members = list(csv.DictReader(stream))
    measurement_reasons = {}
    ids = {r["source_id"] for r in cohort if r["status"] == "ok"}
    for member in members:
        if member["source_id"] in ids and member["status"] == "excluded":
            reason = member["reason"]
            measurement_reasons[reason] = measurement_reasons.get(reason, 0) + 1
    missed = "".join(f"<li>{escape(k)} · {v}</li>" for k, v in sorted(measurement_reasons.items()))
    geom = []
    for row in results:
        facts = []
        for metric in ("phd", "mle"):
            def estimate(origin):
                return (value(row[f"{metric}_{origin}_mean"]) + " ± "
                        + value(row[f"{metric}_{origin}_sd"]))
            facts.append(f"{metric.upper()}: H {estimate('human')}, G {estimate('generated')}")
        geom.append(f"<dt>{escape(row['scope'])}</dt><dd>{' · '.join(facts)}</dd>")
    totals = next(r for r in results if r["scope"] == "ALL")
    mode = "Техническая проверка с подменёнными моделями" if conditions["synthetic"] else "Серверный эксперимент"
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Итерация {escape(conditions['run_id'])}</title><style>
body{{max-width:1100px;margin:3rem auto;padding:0 1rem;color:#173331;background:#fafaf6;font:16px/1.55 system-ui}}
h1,h2{{line-height:1.2}}th,td{{padding:.6em;text-align:right;border-bottom:1px solid #ccc}}table{{border-collapse:collapse}}
img{{width:100%}}a{{color:#12605b}}section{{overflow:auto}}</style>
<h1>Итерация {escape(conditions['run_id'])}</h1><p>{mode}. Пакет {escape(conditions['dataset_id'])}.
Исходников {len(cohort)}, прошли генерацию {sum(r['status']=='ok' for r in cohort)}.</p>
<h2>Измерения на пригодных парах</h2><section><table><thead><tr>{heads}</tr></thead><tbody>{rows}</tbody></table></section>
<p>Дивергенции выражены в натах. H обозначает исходные тексты, G — генерации. Прочерк означает неопределённое значение.</p>
<h2>Распределение средних по окнам</h2><img src="{chart_name}" alt="Число статей в интервалах TTS по происхождению и языку">
<h2>Размерность документов</h2><p>Среднее и стандартное отклонение в каждом срезе.</p><dl>{''.join(geom)}</dl>
<h2>Состав корпуса</h2><p>В расчёт вошли {totals['n_pairs_ru']} пар RU и {totals['n_pairs_en']} пар EN.
Исключений при генерации {sum(reasons.values())}, при проверке измерений {sum(measurement_reasons.values())}.</p>
<ul>{exclusions}{missed}</ul>
<p><a href="tables/summary.csv">Сводная таблица</a> · <a href="tables/documents.csv">Измерения документов</a> ·
<a href="tables/memberships.csv">Состав срезов и причины исключений</a> · <a href="tables/windows.csv">Окна</a> ·
<a href="tables/histogram.csv">Данные графика</a> · <a href="conditions.json">Условия запуска</a></p></html>"""
    write_bytes(path / "report.html", html.encode("utf-8"))
