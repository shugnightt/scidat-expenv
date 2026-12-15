"""Render a Russian-language report from the saved scientific tables."""
import base64
import csv
import os
from collections import Counter
from html import escape
from pathlib import Path
from urllib.parse import quote

from .io import read, save, table, write_bytes
from .profiling import span
from .report_charts import render_charts
from .report_targets import target_comparisons


LABELS = {
    "scope": "Срез", "n_pairs": "Пар", "kltts": "KL_TTS", "kl_h_to_g": "KL H→G",
    "kl_g_to_h": "KL G→H", "wasserstein_tts": "W₁ TTS", "kl_sum": "ΣKL", "jsd": "JSD",
    "delta_shift": "Δ_shift", "klshuffle_index": "KL_shuffle · индексная",
    "klshuffle": "KL_shuffle · парная",
}
STAT_LABELS = {"phd": "PHD документа", "mle": "MLE", "tts": "Среднее TTS статьи",
               "perturbation": "Сдвиг после замен", "shuffle": "Сдвиг после перестановки"}
REASONS = {
    "language_balance": "Выравнивание численности языков",
    "no_eligible_other_language": "Нет пригодных пар второго языка",
    "no_eligible_pairs": "Нет пригодных пар",
    "fewer_than_two_pairs": "В срезе меньше двух пригодных пар",
    "zero_observed_shuffle_mass": "Сумма сдвигов перестановки равна нулю",
    "zero_raw_shuffle_mass": "Сумма сдвигов перестановки равна нулю",
    "no_shared_language_with_both_classes": "Нет общего языка для обоих классов",
    "nonpositive_mean_perturbation": "Средний сдвиг после замены равен нулю",
    "summary_blocks_invalid": "Нарушена структура конспекта",
    "summary_content_exceeds_50_percent_of_source": "Содержательная часть конспекта длиннее половины исходника",
}

STYLE = """
:root{color-scheme:light;--ink:#192c35;--sub:#455c66;--line:#cbd6d8;--teal:#116660;--tint:#e9f3ef;
--amber:#884514;--paper:#fff;--back:#f5f6f3;--serif:Georgia,'Times New Roman',serif}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:1rem}
body{margin:0;background:var(--back);color:var(--ink);font:16px/1.53 'Source Sans 3','Segoe UI',Arial,sans-serif}
:focus-visible{outline:3px solid #0068aa;outline-offset:3px}
main,header .wrap,nav .wrap{width:min(1160px,94%);margin-inline:auto}
header{background:#18323b;color:white;padding:2.8rem 0 1.8rem}
header p{color:#e0e8e6;margin:.45rem 0 0}h1,h2,h3{line-height:1.19;margin:0;font-weight:600}
h1,h2{font-family:var(--serif)}h1{font-size:clamp(2rem,4vw,3.3rem)}h2{font-size:clamp(1.6rem,3vw,2.15rem)}
h3{font-size:1.15rem}code{font: .91em 'IBM Plex Mono',Consolas,monospace;overflow-wrap:anywhere}
header code{color:#fff}nav{background:#fff;border-bottom:1px solid var(--line)}
nav .wrap{display:flex;gap:.4rem 1.35rem;flex-wrap:wrap;padding:.75rem 0}
nav a{font-weight:600;text-decoration:none}nav a:hover{text-decoration:underline}
a{color:var(--teal);text-decoration-thickness:.08em;text-underline-offset:.16em}
main{padding-bottom:3rem}section{margin-top:2.2rem}section>p{color:var(--sub);max-width:88ch}
.summary{display:flex;flex-wrap:wrap;gap:1px;background:#cad4d1;border:1px solid #cad4d1;border-radius:.55rem;
overflow:hidden;margin:1.35rem 0 0}.summary div{background:white;padding:.9rem 1.1rem;flex:1 1 155px}
.summary dt{font-size:.87rem;color:var(--sub)}.summary dd{margin:0;font-size:1.65rem;color:var(--ink);font-weight:650;font-variant-numeric:tabular-nums}
.grid{display:grid;gap:1rem}.card{background:var(--paper);border:1px solid var(--line);border-radius:.55rem;padding:1rem 1.2rem}
.scroll{overflow:auto;max-width:100%;background:var(--paper);border:1px solid var(--line);border-radius:.5rem;margin:.85rem 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;line-height:1.35}
th,td{padding:.62rem .76rem;border-bottom:1px solid #dfe6e5;text-align:right}
th{background:#eaf0ef;color:#2c464a;font-size:.88rem;font-weight:650}
td{white-space:nowrap}th:first-child,td:first-child{text-align:left}tr:last-child td{border-bottom:0}
tr:nth-child(even) td{background:#f8faf9}tr:hover td{background:#f0f6f4}
td.text{text-align:left;white-space:normal} .status{font-weight:650}.met{color:var(--teal)}.above{color:var(--amber)}.unavailable{color:var(--sub)}
figure{margin:0}figure img{display:block;width:100%;height:auto;margin:1rem 0 .8rem}
figcaption,.small{font-size:.92rem;color:var(--sub)}figcaption p{margin:.4rem 0}
details{margin:.85rem 0}summary{color:var(--teal);font-weight:650;cursor:pointer}
.links{display:flex;gap:.4rem 1.15rem;flex-wrap:wrap}.links a{white-space:normal}
@media(max-width:690px){header{padding:1.8rem 0 1.2rem}main,header .wrap,nav .wrap{width:94%}
section{margin-top:1.6rem}th,td{padding:.5rem .55rem}.card{padding:.8rem}.summary div{flex-basis:44%}
#goals thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
#goals tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));padding:.6rem;border-bottom:1px solid var(--line)}
#goals tr:last-child{border:0}#goals td{background:white;border:0;text-align:left;white-space:normal}
#goals td:first-child{grid-column:1/-1;font-weight:700;color:var(--teal)}
#goals td:nth-child(n+2)::before{display:block;color:var(--sub);font-size:.78rem}
#goals td:nth-child(2)::before{content:"Получено"}#goals td:nth-child(3)::before{content:"Цель"}
#goals td:nth-child(4)::before{content:"Отклонение"}#goals td:nth-child(5)::before{content:"Результат"}}
@media print{body{background:white;font-size:10pt}header{color:var(--ink);background:white;padding:.5rem 0}
header p,header code{color:var(--ink)}nav{display:none}main,header .wrap{width:100%}section{margin-top:1.2rem}
figure,.summary,tr{break-inside:avoid}.scroll{overflow:visible}th,td{padding:.3rem}a{color:inherit}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""


def value(item, *, signed=False):
    if item is None or item == "":
        return "—"
    if isinstance(item, float):
        return format(item, "+.5g" if signed else ".5g")
    return escape(str(item))


def file_link(path, output, label):
    try:
        href = quote(Path(os.path.relpath(path, output)).as_posix(), safe="/")
    except ValueError:  # Windows paths on different volumes.
        href = path.resolve().as_uri()
    return f'<a href="{escape(href, quote=True)}">{escape(label)}</a>'


def html_table(headers, rows, title, *, table_id=None):
    ident = f' id="{table_id}"' if table_id else ""
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return (f'<div class="scroll"><table{ident} aria-label="{escape(title, quote=True)}">'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def target_section(comparison, output):
    status_names = {"met": "В пределах цели", "above": "Выше цели", "unavailable": "Нет оценки"}
    status_names.update(passed="В пределах цели", exceeded="Выше цели", incomparable="Несопоставимо",
                        observation_unavailable="Оценка недоступна", threshold_unavailable="Ориентир недоступен")
    cells = []
    for row in comparison["rows"]:
        state = row["status"]
        badge = f'<span class="status {escape(state)}">{status_names[state]}</span>'
        if row["reason"]:
            badge += f'<br><small>{escape(REASONS.get(row["reason"], row["reason"]))}</small>'
        cells.append((escape(row["label"]), value(row["compared"]), "≤ " + value(row["limit"]) if row["limit"] is not None else "—",
                      value(row["gap"], signed=True), badge))
    targets = html_table(("Метрика", "Получено", "Рабочая цель", "Отклонение от цели", "Результат"),
                         cells, "Сравнение трёх основных метрик с целями", table_id="goals")
    source = f'<a href="{escape(comparison["source_url"], quote=True)}">Таблица 3 статьи</a>'
    json_link = file_link(output / "target-comparison.json", output, "Сравнение в JSON")
    csv_link = file_link(output / "target-comparison.csv", output, "Сравнение в CSV")
    return f"""<section id="targets"><h2>Целевые значения</h2>
<p>Оценка по всем пригодным парам (ALL). Для Δshift с целью сравнивается модуль.
В столбце отклонения показано полученное значение за вычетом цели. Положительное число означает превышение.</p>
{targets}<p class="small">{json_link} · {csv_link}</p>
<details><summary>Как выбраны цели</summary><p>{escape(comparison['method'])}</p>
<p>{escape(comparison['reference_population'])}</p>
<p class="small">{escape(comparison['protocol_source'])} {source}</p></details></section>"""


def metric_section(results):
    rows = [[value(row.get(key)) for key in LABELS] for row in results]
    table_html = html_table(LABELS.values(), rows, "Корпусные метрики", table_id="metrics")
    reasons = []
    for row in results:
        missing = dict.fromkeys(REASONS.get(row[k],row[k]) for k in
                                ("reason","klshuffle_reason","klshuffle_index_reason","delta_shift_reason")
                                if row.get(k))
        if missing:
            label = ", ".join(missing)
            reasons.append(f"<li>{escape(row['scope'])} · {escape(label)}</li>")
    explanation = "<ul>" + "".join(reasons) + "</ul>" if reasons else ""
    return f"""<section id="metrics-section"><h2>Метрики по языкам и корпусу</h2>
<p>ALL объединяет языки. H обозначает исходные статьи, G — сгенерированные.
Для TTS каждую статью представляет одно среднее по её окнам. Дивергенции выражены в натах.</p>
{table_html}<p class="small">Для внешних сравнений используем индексную KL_shuffle и модуль Δ_shift.
Парная KL_shuffle сопоставляет отклики на одном исходнике. В таблице Δ_shift сохраняет знак.
W₁ измеряет расстояние Вассерштейна в единицах TTS. Малой разности двух KL недостаточно для вывода о близости распределений.
Прочерк означает, что значение отсутствует.</p>{explanation}</section>"""


def controls_section(path, results, targets):
    profile_file = path / "tables/profile-summary.json"
    if not profile_file.is_file():
        return ""
    histogram = html_table(("Срез", "Пар", "KL_TTS α=0,5", "KL_TTS α=10⁻⁶", "Односторонне пустых корзин",
                            "Парная KL", "Индексная KL", "P2,5 порядка", "P97,5 порядка"),
                           ([value(row.get(k)) for k in ("scope","n_pairs","kltts_alpha_05","kltts_alpha_1e_6",
                             "one_sided_empty_bins","klshuffle","klshuffle_index","klshuffle_index_low",
                             "klshuffle_index_high")] for row in results), "Сглаживание и порядок")
    controls = html_table(("Контроль","Профиль","Измерение","Срез","Пар","Среднее H","Среднее G",
                           "Δ_shift","Парная KL","Индексная KL","Причина пропуска"),
                          ([value(row[k]) for k in ("control","profile","metric","scope","n_pairs","mean_h",
                            "mean_g","delta_shift","paired_kl","index_kl","reason")] for row in read(profile_file)),
                          "Сопоставление на одних статьях")
    evidence = read(path / "tables/distributions.json")
    diagnostic = []
    bound = next((r["limit"] for r in targets["rows"] if r["metric"] == "kltts" and r["pass"] is not None), None)
    for row in results:
        for item in evidence.get(row["scope"], {}).get("leave_one_tail_pair_out", []):
            estimates = {p["alpha"]: p["kltts"] for p in item["profiles"]}
            change = None
            if row["scope"] == "ALL" and bound is not None and row["pseudocount"] == 0.5:
                change = "да" if (estimates[0.5] <= bound) != (row["kltts"] <= bound) else "нет"
            diagnostic.append(tuple(value(v) for v in (row["scope"],item["source_id"],item["human_tts"],
                              item["generated_tts"],estimates[0.5],estimates[1e-6],change)))
    tail_table = html_table(("Срез","Исключённая пара","TTS H","TTS G","KL_TTS α=0,5","KL_TTS α=10⁻⁶",
                            "Изменение решения ALL"), diagnostic, "Чувствительность к крайним наблюдениям")
    return (f'<section><h2>Чувствительность к сглаживанию и порядку</h2>{histogram}'
            '<p>Перцентили описывают разброс 128 выравниваний. '
            'Обе оценки KL_TTS используют одни счётчики.</p>'
            f'<details><summary>Исключение одной пары с крайним TTS на фиксированной сетке</summary>{tail_table}</details>'
            f'<details><summary>Сдвиги по контрольным профилям на общих парах</summary>{controls}</details></section>')


def gallery(charts, path, output):
    figures = []
    for chart in charts:
        title = escape(chart["title"])
        url = quote(chart["filename"], safe="/")
        # The page can be opened alone or from JupyterLab's sandboxed HTML viewer.
        encoded = base64.b64encode((output / chart["filename"]).read_bytes()).decode("ascii")
        sources = " · ".join(file_link(path / source, output, Path(source).name) for source in chart["sources"])
        figures.append(f'''<figure class="card"><h3>{title}</h3>
<a href="{url}" aria-label="Открыть SVG «{title}» в полном размере"><img src="data:image/svg+xml;base64,{encoded}" alt="{title}"></a>
<figcaption><p>{escape(chart["caption"])}</p><p>Данные графика · {sources}</p></figcaption></figure>''')
    return '<section id="figures"><h2>Графики</h2><div class="grid" style="margin-top:.85rem">' + "".join(figures) + "</div></section>"


def statistics_section(results):
    groups = []
    for row in results:
        scope = escape(row["scope"])
        data = []
        for metric, label in STAT_LABELS.items():
            cells = [label]
            for origin in ("human", "generated"):
                cells.extend(value(row.get(f"{metric}_{origin}_{stat}")) for stat in ("defined","mean","sd","median","p95","max"))
            data.append(cells)
        table_html = html_table(("Показатель", "n H", "Среднее H", "SD H", "Медиана H", "P95 H", "Максимум H",
                                 "n G", "Среднее G", "SD G", "Медиана G", "P95 G", "Максимум G"),
                                data, f"Статистики документов {scope}")
        groups.append(f'<details {"open" if scope == "ALL" else ""}><summary>{scope} · пар {value(row["n_pairs"])}</summary>{table_html}</details>')
    return ('<section id="statistics"><h2>Статистики по статьям</h2>'
            '<p>Среднее, стандартное отклонение (SD) и медиана по статьям, вошедшим в сравнение.</p>'
            + "".join(groups) + "</section>")


def corpus_section(results, cohort, members):
    source_counts = Counter(r["lang"].upper() for r in cohort)
    complete_counts = Counter(r["lang"].upper() for r in cohort if r["status"] == "ok")
    kept_ids = {r["source_id"] for r in cohort if r["status"] == "ok"}
    counts = []
    lengths = []
    diagnostics = []
    for row in results:
        scope = row["scope"]
        count = len(cohort) if scope == "ALL" else source_counts[scope]
        complete = len(kept_ids) if scope == "ALL" else complete_counts[scope]
        counts.append((escape(scope), value(count), value(complete), value(row["n_pairs"]),
                       value(count-complete), value(complete-row["n_pairs"])))
        lengths.append((escape(scope), value(row.get("median_length_ratio")),
                        value(row.get("within_20pct_length")), value(row.get("n_length_ratios"))))
        diagnostics.append(tuple(value(row.get(k)) for k in
                                 ("scope", "tv", "wasserstein_tts", "bins", "empty_bins_human", "empty_bins_generated",
                                  "zero_shuffle_human", "zero_shuffle_generated", "zero_perturbation_human",
                                  "zero_perturbation_generated")))
    counts_table = html_table(("Срез", "Исходники", "Полные статьи", "В расчёте", "Исключено при генерации",
                               "Исключено после генерации"), counts, "Отбор и состав корпуса")
    reasons = Counter(("Генерация", r.get("reason") or r["status"], r["lang"].upper())
                      for r in cohort if r["status"] != "ok")
    for member in members:
        if member["source_id"] in kept_ids and member["status"] == "excluded":
            reasons["Измерения и баланс", member["reason"], member["lang"].upper()] += 1
    reason_html = ""
    if reasons:
        rows = []
        for stage, code in sorted({(stage, code) for stage, code, _ in reasons}):
            ru, en = reasons[stage, code, "RU"], reasons[stage, code, "EN"]
            title = escape(REASONS.get(code, code))
            rows.append((stage, title, value(ru), value(en), value(ru + en)))
        reason_html = '<h3>Причины исключений</h3>' + html_table(("Этап", "Причина", "RU", "EN", "Всего"),
                                                                 rows, "Причины исключений")
    length_table = html_table(("Срез", "Медиана отношения длин G/H", "В пределах ±20%", "Пар с длиной"),
                              lengths, "Длины полных статей")
    diag_table = html_table(("Срез", "TV", "Васерштейн", "Корзин", "Пустых H", "Пустых G",
                             "Нулевые перестановки H", "Нулевые перестановки G", "Нулевые замены H", "Нулевые замены G"),
                            diagnostics, "Диагностика метрик")
    return f"""<section id="corpus"><h2>Состав корпуса</h2>{counts_table}{reason_html}
<h3>Соответствие длине исходника</h3>
<p>Длина в символах. В знаменатель входят все полные статьи с известной длиной,
включая исключённые при последующем отборе. Диапазон ±20% соответствует отношению G/H от 0,8 до 1,2.</p>
{length_table}<details><summary>Заполнение корзин TTS и нулевые сдвиги</summary>{diag_table}</details></section>"""


def render(path, output_dir=None):
    """Write a report in the run, or publish a separate view linked to its immutable inputs."""
    path = Path(path).resolve()
    output = Path(output_dir).resolve() if output_dir is not None else path
    if output != path and output.is_relative_to(path):
        raise ValueError("Для производного отчёта выберите папку вне исходного результата.")
    output.mkdir(parents=True, exist_ok=True)
    with span("report.read.summary"):
        results = read(path / "tables/summary.json")
    with span("report.read.cohort"):
        cohort = read(path / "cohort.json")
    with span("report.read.conditions"):
        conditions = read(path / "conditions.json")
    with span("report.read.memberships"):
        with (path / "tables/memberships.csv").open(encoding="utf-8-sig", newline="") as stream:
            members = list(csv.DictReader(stream))
    with span("report.targets"):
        comparison = target_comparisons(results, conditions)
        save(output / "target-comparison.json", comparison)
        table(output / "target-comparison.csv", comparison["rows"][0].keys(), comparison["rows"])
        saved_comparison = read(output / "target-comparison.json")
    with span("report.charts"):
        charts = render_charts(path, output)
    with span("report.html.compose"):
        run_id = escape(conditions["run_id"])
        dataset = escape(conditions["dataset_id"])
        mode = "Технический прогон с подменой моделей" if conditions["synthetic"] else "Серверный эксперимент"
        total = next(r for r in results if r["scope"] == "ALL")
        counts = (("Исходных документов", len(cohort)), ("Полных статей", sum(r["status"] == "ok" for r in cohort)),
                  ("Пар в расчёте", total["n_pairs"]),
                  ("Пар RU / EN", f"{total['n_pairs_ru']} / {total['n_pairs_en']}"))
        summary = "".join(f"<div><dt>{label}</dt><dd>{value(n)}</dd></div>" for label, n in counts)
        artifacts = [
            ("tables/summary.json", "Метрики · JSON"), ("tables/summary.csv", "Метрики · CSV"),
            ("tables/documents.csv", "Измерения статей"), ("tables/memberships.csv", "Состав и исключения"),
            ("tables/windows.csv", "Окна TTS"), ("tables/histogram.csv", "Корзины TTS"),
            ("cohort.json", "Результат генерации"), ("conditions.json", "Условия запуска"),
        ]
        if conditions.get("profiling"):
            artifacts.append(("profiling/report.html", "Профиль времени и памяти"))
        for name, label in (("distributions.json","Распределения и выравнивания"),
                            ("dose-report.html","Доступность словарных замен и достигнутая доза"),
                            ("profile-summary.csv","Контрольные профили"), ("profile-memberships.csv","Состав контролей"),
                            ("profile-alignments.json","Расписание индексных оценок")):
            if (path / "tables" / name).is_file():
                artifacts.append(("tables/" + name, label))
        links = "".join(file_link(path / name, output, label) for name, label in artifacts)
        rev = conditions.get("git_head")
        revision = f" · Git <code>{escape(rev[:12])}</code>" if rev else ""
        html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SciDat · {run_id}</title><style>{STYLE}</style></head><body>
<header><div class="wrap"><h1>Отчёт по эксперименту</h1>
<p><code>{run_id}</code> · {mode}</p><p>Набор <code>{dataset}</code>{revision}</p></div></header>
<nav aria-label="Разделы отчёта"><div class="wrap"><a href="#targets">Цели</a><a href="#metrics-section">Метрики</a>
<a href="#figures">Графики</a><a href="#statistics">Статистики</a><a href="#corpus">Корпус</a><a href="#data">Данные</a></div></nav>
<main><dl class="summary">{summary}</dl>
{target_section(saved_comparison, output)}{metric_section(results)}{controls_section(path, results, saved_comparison)}{gallery(charts, path, output)}
{statistics_section(results)}{corpus_section(results, cohort, members)}
<section id="data"><h2>Данные запуска</h2><div class="card links" style="margin-top:.85rem">{links}</div></section>
</main></body></html>"""
    with span("report.html.write"):
        write_bytes(output / "report.html", html.encode("utf-8"))
