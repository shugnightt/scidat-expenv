"""Read a frozen study, then join publications for comparison at report time only."""
import csv
import json
import math
import statistics
import tempfile
from html import escape
from pathlib import Path

from pipeline.io import filehash, read, save, table, write_bytes
from pipeline.report import STYLE, file_link, html_table

from .report_figures import CLASSES, render_figures
from .sampling import stream_jsonl


PACKAGE = Path(__file__).parent
GRITSAI = "https://arxiv.org/pdf/2410.14677v3"
LLMTRACE = "https://arxiv.org/pdf/2509.21269v2"
LLM_ROWS = ("ghostbuster", "mgtbench", "m4", "mage", "semeval24-multi", "ruatd",
            "llmtrace-en", "llmtrace-ru")
METRICS = ("kl_tts", "phd_human_mean", "phd_human_std", "phd_machine_mean", "phd_machine_std",
           "delta_shift", "kl_shuffle")
METRIC_LABEL = {"kl_tts": "KL_TTS", "phd_human_mean": "PHD human · среднее",
                "phd_human_std": "PHD human · SD", "phd_machine_mean": "PHD machine · среднее",
                "phd_machine_std": "PHD machine · SD", "delta_shift": "Δ_shift", "kl_shuffle": "KL_shuffle"}
OBSERVATIONS = {"tts": "Среднее оконных PHD", "phd": "Глобальная PHD",
                "perturb_shift": "Сдвиг после замен", "shuffle_shift": "Сдвиг после перестановки"}
STABILITY_FIELDS = ("dataset", "observation", "label", "sampled", "defined", "std", "q25", "median", "q75")
SHORT = {"tweepfake", "ruatd", "autex23-eng", "autex23-esp"}
HEADERS = ("Dataset", "KL<sub>TTS</sub> ↓", "PHD<sub>human</sub>", "PHD<sub>machine</sub>",
           "Δ<sub>shift</sub> ↓", "KL<sub>shuffle</sub> ↓")
EXTRA_STYLE = """
.paper{background:white;padding:.6rem 1rem;overflow:auto}.paper table{font-family:Georgia,serif;
width:max-content;max-width:none;min-width:76%;margin:.5rem auto;line-height:1.26;
border-block:1.5px solid #293138}.paper td,.paper th{
background:white;text-align:center;border:0;padding:.19rem .72rem;white-space:nowrap;color:#151c20}
.paper tr:nth-child(even) td,.paper tr:hover td{background:white}
.paper th{font-size:1rem;font-weight:normal;border-bottom:1px solid #293138}
.paper :is(td,th)+:is(td,th){border-left:1px solid #5b6162}
.paper :is(td,th):first-child{text-align:left}.paper .group td{border-top:1px solid #293138}
.paper .additional td{border-top:3px double #293138}pre{overflow:auto;max-height:32rem;
background:#fff;padding:.8rem;white-space:pre-wrap;overflow-wrap:anywhere}
.issue{background:#fff2de;border-left:3px solid #a56921;padding:.5rem .85rem}
.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:.9rem}
.plots figure:first-child{grid-column:1/-1}.plots figure{border:1px solid #dfe6e5;background:#fff;padding:.65rem}
.plots a{display:block}.note{font-size:.92em;color:#455c66}.links{margin-top:.6rem}
.coverage td{white-space:normal}.scroll td.wrap{white-space:normal;text-align:left}
"""


def _reference(filename):
    with (PACKAGE / "references" / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _num(value, digits=None):
    if value is None:
        return "—"
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected finite number or null, got {value!r}")
    return format(value, f".{digits}f" if digits is not None else ".7g")


def _flat(metrics):
    values = {key: metrics.get(key) for key in ("kl_tts", "delta_shift", "delta_shift_abs", "kl_shuffle")}
    if values["delta_shift"] is not None:
        if values["delta_shift_abs"] is None or not math.isclose(abs(values["delta_shift"]),
                                                                 values["delta_shift_abs"], abs_tol=0.0):
            raise ValueError("Signed and absolute Δshift disagree in summary")
    for label in CLASSES:
        key = "phd_" + label
        summary = metrics.get(key) or {}
        values[key + "_mean"] = summary.get("mean")
        values[key + "_std"] = summary.get("std")
    for value in values.values():
        _num(value)
    return values


def _mean_sd(values, label, fixed=False):
    mean, std = (values["phd_" + label + suffix] for suffix in ("_mean", "_std"))
    if mean is None and std is None:
        return "—"
    def rounded(x):
        s = _num(x, 2)
        return s if fixed else s.rstrip("0").rstrip(".")
    return f"{rounded(mean)} ± {rounded(std)}"


def _paper_table(ident, headers, rows):
    header = "".join(f'<th scope="col">{h}</th>' for h in headers)
    cells = "".join(f'<tr class="{group}">' + "".join(f"<td>{v}</td>" for v in values) + "</tr>"
                    for group, values in rows)
    return (f'<div class="paper"><table id="{ident}"><thead><tr>{header}</tr></thead>'
            f'<tbody>{cells}</tbody></table></div>')


def _comparisons(refs, observed, datasets, smoke):
    comparisons = []
    for ref in refs:
        slug = ref["dataset"]
        second = slug.startswith("llmtrace-")
        result = datasets.get(slug, {})
        fields = [(field, False) for field in METRICS]
        if not second:
            fields.insert(-1, ("delta_shift", True))
        for field, magnitude in fields:
            value = observed[slug]["delta_shift_abs" if magnitude else field]
            raw = ref[field]
            benchmark = float(raw) if raw else None
            if benchmark is None:
                status = "author_dash_short_text" if slug == "tweepfake" else "unpublished"
            elif smoke:
                status = "technical_fixture"
            elif value is None:
                status = "no_estimate"
            else:
                status = "descriptive"
            difference = abs(value - benchmark) if status == "descriptive" else None
            relative = 100 * difference / abs(benchmark) if difference is not None and benchmark else None
            metric = field.removesuffix("_mean").removesuffix("_std")
            coverage = result.get("coverage", {}).get(metric, {})
            cause = result.get("metrics", {}).get(metric + "_reason")
            if status == "descriptive":
                if metric in ("phd_human", "phd_machine", "kl_tts"):
                    cause = ("Малая длина и исключение коротких документов." if slug in SHORT else
                             "Отбор документов, токенизация и случайные подмножества для PHD.")
                    if metric == "kl_tts":
                        cause += " Параметры окон, интервалов и сглаживания."
                elif metric == "delta_shift":
                    cause = "Охват конкретного языка словарём, выбор синонимов и контекст энкодера."
                else:
                    cause = "Сегментация, порядок документов каждого класса и сглаживание нулевых весов."
            elif status == "no_estimate" and not cause:
                cause = "; ".join(map(str, result.get("issues", []))) or result.get("status", "not_run")
            comparisons.append({"dataset": slug, "metric": field, "presentation": "magnitude" if magnitude else
                "signed" if field == "delta_shift" else "identity", "published": benchmark,
                                "observed": value, "absolute_difference": difference,
                                "relative_difference_percent": relative, "status": status,
                                "run_status": result.get("status", "not_run"),
                                "selected": coverage.get("selected"), "defined": coverage.get("defined"),
                                "coverage_note_or_possible_factor": cause,
                                "publication": (LLMTRACE if second else GRITSAI) + "#page=6"})
    return comparisons


def _emphasis(refs, observed, smoke):
    # The paper does not define a threshold. Preserve its number of highlighted
    # ranks when an independently observed column is complete; include ties.
    bold = set()
    if smoke:
        return bold
    for metric, style in (("kl_tts", "kl_tts_style"), ("delta_shift_abs", "delta_style"),
                          ("kl_shuffle", "shuffle_style")):
        candidates = [r for r in refs if not r["dataset"].startswith("llmtrace-")
                      and (metric != "kl_tts" or r["dataset"] not in SHORT)]
        scores = [observed[r["dataset"]][metric] for r in candidates]
        k = sum(r[style] == "bold" for r in candidates)
        if k and all(v is not None for v in scores):
            boundary = sorted(scores)[k - 1]
            bold.update((r["dataset"], metric) for r, score in zip(candidates, scores) if score <= boundary)
    return bold


def _observed_table(refs, observed, smoke):
    bold = _emphasis(refs, observed, smoke)
    rows = []
    for ref in refs:
        slug, name = ref["dataset"], ref["name"]
        values = observed[slug]
        def display(field):
            val = _num(values[field], 3)
            if (slug, "delta_shift_abs" if field == "delta_shift" else field) in bold:
                val = f"<strong>{val}</strong>"
            if field == "kl_tts" and ref.get("kl_tts_style") == "underline":
                val = f'<u title="Короткие тексты в таблице 3">{val}</u>'
            return val
        group = "group" if slug == "semeval24-mono" else "additional" if slug == "llmtrace-en" else ""
        rows.append((group, [escape(name), display("kl_tts"), _mean_sd(values, "human"),
                             _mean_sd(values, "machine"), display("delta_shift"), display("kl_shuffle")]))
    return _paper_table("table3", HEADERS, rows)


def _llmtrace_table(names, observed):
    rows = []
    for slug in LLM_ROWS:
        values = observed[slug]
        new = slug.startswith("llmtrace-")
        cells = [names[slug], _num(values["kl_tts"], 4 if new else 3), _mean_sd(values, "human", fixed=True),
                 _mean_sd(values, "machine", fixed=True),
                 _num(values["delta_shift" if new else "delta_shift_abs"], 5 if new else 3)]
        if new:
            cells = [f"<strong>{v}</strong>" for v in cells]
        rows.append(("group" if slug == "llmtrace-en" else "", cells))
    return _paper_table("table2", (*HEADERS[:4], "|Δ<sub>shift</sub>| ↓ *"), rows)


def _stats(refs, datasets, scope):
    rows, records = [], []
    for ref in refs:
        slug = ref["dataset"]
        stats = datasets.get(slug, {}).get("statistics", {})
        data = stats.get(scope, {})
        counts = data.get("by_label", {})
        lengths = data.get("characters", {})
        langs = ", ".join(sorted(data.get("by_language", {})))
        scope_name = "Выборка" if scope == "sample" else stats.get("source_scope", "Источник")
        complete = data.get("complete_corpus") if scope == "source" else None
        row = dict(dataset=slug, scope=scope, scope_description=scope_name, complete_corpus=complete,
                   languages=langs, n=data.get("documents"), n_machine=counts.get("machine", 0) if data else None,
                   n_human=counts.get("human", 0) if data else None)
        for statistic in ("mean", "median"):
            for label in ("machine", "human"):
                row[f"{label}_{statistic}"] = lengths.get(label, {}).get(statistic)
        records.append(row)
        def pair(prefixes):
            return " / ".join(_num(row[key]) for key in prefixes)
        rows.append([escape(ref["name"]), escape(langs) or "—", _num(row["n"]),
                     pair(("n_machine", "n_human")), pair(("machine_mean", "human_mean")),
                     pair(("machine_median", "human_median")),
                     ("Полный" if complete else "Часть") + " · " + escape(scope_name) if data and scope == "source"
                     else "Выбрано" if data else "—"])
    return html_table(("Dataset", "Языки", "Документов", "G / H", "Средняя длина, G / H",
                       "Медиана длины, G / H", "Охват"), rows, "Статистика " + scope), records


def _published_stats():
    rows = [[escape(row["name"]), escape(row["languages"]), row["total_k"],
             row["machine_k"] + " / " + row["human_k"], row["machine_mean"] + " / " + row["human_mean"],
             row["machine_median"] + " / " + row["human_median"]] for row in _reference("table1.csv")]
    return html_table(("Dataset", "Языки", "Текстов, тыс.", "G / H, тыс.", "Средняя длина, G / H",
                       "Медиана длины, G / H"), rows, "Опубликованная таблица 1")


def _comparison_html(refs, comparisons):
    blocks = []
    labels = {"technical_fixture": "Технический тест", "no_estimate": "Нет оценки",
              "unpublished": "Не опубликовано", "descriptive": "Сопоставление",
              "author_dash_short_text": "В статье прочерк · короткие тексты"}
    for ref in refs:
        rows = []
        for item in comparisons:
            if item["dataset"] != ref["dataset"]:
                continue
            m = item["metric"]
            metric_label = ("|Δ_shift| · по модулю" if item["presentation"] == "magnitude" else
                            "Δ_shift · со знаком" if m == "delta_shift" else METRIC_LABEL[m])
            published = ref[m] or "—"
            style = ref.get({"kl_tts":"kl_tts_style", "delta_shift":"delta_style", "kl_shuffle":"shuffle_style"}.get(m))
            if style == "bold":
                published = f"<strong>{published}</strong>"
            elif style == "underline":
                published = f"<u>{published}</u>"
            note = escape(str(item["coverage_note_or_possible_factor"] or ""))
            coverage = (f'{_num(item["defined"])} / {_num(item["selected"])}'
                        if item["selected"] is not None else "—")
            rows.append([metric_label, published, _num(item["observed"]), _num(item["absolute_difference"]),
                         _num(item["relative_difference_percent"]), coverage, labels[item["status"]],
                         f'<span style="display:inline-block;min-width:16rem;white-space:normal">{note}</span>'])
        blocks.append(f'<details><summary>{escape(ref["name"])}</summary>' + html_table(
            ("Показатель", "Статья", "Расчёт", "|расчёт − статья|", "Отн. отклонение, %",
             "Определено / выбрано", "Сопоставимость", "Ограничение или возможный фактор"),
            rows, ref["name"] + " · сравнение") + "</details>")
    return "".join(blocks)


def _json_text(obj):
    return escape(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def _asset(path, output, label):
    return file_link(path, output, label) if path.is_file() else ""


def _observations(run, slug, entry):
    path = run / "datasets" / slug / "documents.jsonl"
    expected = entry.get("documents_sha256")
    if expected and (not path.is_file() or filehash(path) != expected):
        raise ValueError(f"{slug}: archived observations disagree with summary.json")
    if not path.is_file() or not entry:
        return []
    documents = list(stream_jsonl(path))
    if any(row.get("label") not in CLASSES for row in documents):
        raise ValueError(f"{slug}: unknown document origin")
    if len({r["id"] for r in documents}) != len(documents):
        raise ValueError(f"{slug}: duplicated document ID")
    return documents


def _descriptive_stability(slug, documents):
    rows = []
    for label in CLASSES:
        group = [row for row in documents if row["label"] == label]
        for field in OBSERVATIONS:
            values = [row[field] for row in group if row.get(field) is not None]
            quartiles = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
            q25, median, q75 = quartiles or (None, None, None)
            rows.append({"dataset": slug, "observation": field, "label": label, "sampled": len(group),
                         "defined": len(values), "std": statistics.pstdev(values) if values else None,
                         "q25": q25, "median": median, "q75": q75})
    return rows


def _dataset_section(run, output, ref, entry, config):
    slug = ref["dataset"]
    name = ref["name"]
    documents = _observations(run, slug, entry)
    stats = entry.get("statistics", {})
    source = entry.get("source", {})
    issues = entry.get("issues", [])
    details = []
    for metric, field in (("KL_TTS", "tts"), ("PHD", "phd"), ("Δ_shift", "perturb_shift"),
                          ("KL_shuffle", "shuffle_shift")):
        counts = [sum(row["label"] == label and row.get(field) is not None for row in documents)
                  for label in CLASSES]
        details.append((metric, *(str(x) for x in counts)))
    figures = []
    if documents and entry.get("requested_metrics", True):
        topology_cfg = config.get("topology", {})
        graph_name = name + " · технический прогон" if config.get("mode") == "smoke" else name
        paths = render_figures(output / "figures" / slug, graph_name, documents,
                               bins=topology_cfg.get("bins", 10), tts_edges=entry.get("metrics", {}).get("tts_edges"))
        captions = ("Рис. 1. Частоты косинусных расстояний. Пунктир отмечает среднее каждого класса.",
                    "Рис. 2 и 4. Доля документов соответствующего класса по интервалам среднего TTS.",
                    "Рис. 3. PHD по классу. Белая точка обозначает медиану, отрезок — квартили 25–75%.")
        for path, caption in zip(paths, captions):
            href = escape(path.relative_to(output).as_posix(), quote=True)
            alt = escape(f"{name}. {caption}", quote=True)
            figures.append(f'<figure><a href="{href}"><img loading="lazy" src="{href}" alt="{alt}"></a>'
                           f"<figcaption>{escape(caption)}</figcaption></figure>")
    inputs = run / "datasets" / slug
    files = [_asset(inputs / "manifest.json", output, "Манифест выборки"),
             _asset(inputs / "documents.jsonl", output, "Наблюдения по документам"),
             _asset(inputs / "prepare-status.json", output, "Статус подготовки")]
    if figures:
        files.append(file_link(output / "figures" / slug / "histograms.csv", output, "Интервалы и частоты · CSV"))
    notes = "".join(f"<li>{escape(str(issue))}</li>" for issue in issues)
    for metric, cause in entry.get("metrics", {}).items():
        if metric.endswith("_reason") and cause:
            notes += f"<li>{escape(metric.removesuffix('_reason'))} — {escape(str(cause))}.</li>"
    for field in ("protocol", "notes"):
        if source.get(field):
            notes += f"<li>{escape(str(source[field]))}</li>"
            break
    if slug in SHORT:
        notes += "<li>Короткие тексты ограничивают интерпретацию топологических показателей (§7, табл. 3).</li>"
    if slug.startswith("llmtrace-"):
        notes += ("<li>Численность наблюдений для табл. 2 Толстых и соавт. отдельно не приведена. "
                  "Схема 500 + 500 создаёт сопоставимую с первой статьёй выборку.</li>")
    if notes:
        notes = f"<ul>{notes}</ul>"
    stability = _descriptive_stability(slug, documents) if documents else []
    dispersion_table = ""
    if stability:
        rows = [(OBSERVATIONS[row["observation"]], row["label"], f'{row["defined"]} / {row["sampled"]}',
                 *(_num(row[key]) for key in ("std", "q25", "median", "q75"))) for row in stability]
        dispersion_table = html_table(("Оценка на документе", "Класс", "Охват", "SD", "P25", "Медиана", "P75"),
                                      rows, "Разброс в замороженной выборке " + name)
    provenance = {k:v for k,v in source.items() if k not in ("notes", "protocol")}
    source_summary = escape(str(source.get("scope", "нет данных о файлах")))
    domains = {k:stats.get("sample", {}).get(k) for k in ("by_language", "by_domain", "by_generator", "by_split")
               if k in stats.get("sample", {})}
    return (f'<details id="corpus-{slug}"><summary>{escape(name)} · {escape(entry.get("status", "не запускался"))}'
            f'</summary><p>Охват исходных данных — {source_summary}.</p>{notes}'
            + html_table(("Документы с определённым значением", "Human", "Machine"), details,
                         "Участие документов " + name)
            + ('<details><summary>Источник, версия, разбиения и состав выборки</summary><pre>'
               + _json_text({"source": provenance, "sample": domains, "coverage": entry.get("coverage", {})})
               + "</pre></details>" if entry else "")
            + dispersion_table + '<div class="plots">' + "".join(figures) + '</div><p class="links">'
            + " · ".join(filter(None, files)) + "</p></details>"), stability


def build_report(run_dir):
    """Write a portable report directory by reading saved results; return its index."""
    run = Path(run_dir).resolve()
    destination = run / "report"
    # Keep a previously usable report if a checksum, plot or table fails during rendering.
    # One-level sibling staging preserves all relative links into the study directory.
    with tempfile.TemporaryDirectory(dir=run, prefix=".report-") as tmp:
        output = Path(tmp)
        _render(run, output)
        paths = sorted(p for p in output.rglob("*") if p.is_file() and p != output / "index.html")
        for path in [*paths, output / "index.html"]:
            target = destination / path.relative_to(output)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
    return destination / "index.html"


def _render(run, output):
    summary, config = read(run / "summary.json"), read(run / "config.json")
    if summary.get("schema")==2:
        from .benchmark_report import render
        return render(run,output)
    datasets = summary["datasets"]
    refs = _reference("table3.csv") + _reference("llmtrace-table2.csv")
    names = {r["dataset"]: r["name"] for r in refs}
    if set(datasets) - set(names):
        raise ValueError("Unknown corpus ID in summary")
    observed = {slug: _flat(datasets.get(slug, {}).get("metrics", {})) for slug in names}
    smoke = summary["mode"] == "smoke"
    comparisons = _comparisons(refs, observed, datasets, smoke)
    table(output / "comparison.csv", comparisons[0].keys(), comparisons)
    save(output / "comparison.json", comparisons)
    result_rows = [{"dataset": slug, "mode": summary["mode"], "backend": summary.get("backend"),
                    "status": datasets.get(slug, {}).get("status", "not_run"), **values}
                   for slug, values in observed.items()]
    table(output / "independent-results.csv", result_rows[0].keys(), result_rows)
    full_html, full = _stats(refs, datasets, "source")
    sample_html, sample = _stats(refs, datasets, "sample")
    table(output / "dataset-statistics.csv", full[0].keys(), [*full, *sample])
    method_links = []
    snapshots = {}
    for name in ("METHODOLOGY.md", "ENCODERS.md", "TOPOLOGY.md", "SHIFTS.md", "DATA_A.md", "DATA_B.md", "REPORT.md"):
        source = PACKAGE / name
        if source.is_file():
            path = output / "methods" / name
            write_bytes(path, source.read_bytes())
            snapshots[name] = filehash(path)
            method_links.append(file_link(path, output, name))
    references = {}
    for source in sorted((PACKAGE / "references").glob("*.csv")):
        path = output / "references" / source.name
        write_bytes(path, source.read_bytes())
        references[source.name] = filehash(path)
    save(output / "report-provenance.json", {
        "config_sha256": filehash(run / "config.json"), "summary_sha256": filehash(run / "summary.json"),
        "report_sources": {p.name:filehash(p) for p in (PACKAGE / "report.py", PACKAGE / "report_figures.py")},
        "reference_files": references,
        "methods": snapshots,
    })
    sections = [_dataset_section(run, output, ref, datasets.get(ref["dataset"], {}), config) for ref in refs]
    dataset_blocks = "".join(html for html, _ in sections)
    table(output / "stability.csv", STABILITY_FIELDS, [row for _, rows in sections for row in rows])
    notice = ('<p class="issue"><strong>Технический прогон.</strong> Числа и рисунки проверяют обработку '
              'малой выборки. Научные отклонения от публикаций для такого запуска не рассчитываются.</p>'
              if smoke else "")
    artifacts = [(run / "config.json", "Конфигурация"), (run / "code.json", "Версия кода"),
                 (run / "environment.json", "Модели и зависимости"), (run / "summary.json", "Машинная сводка"),
                 (run / "measurement-status.json", "Журнал измерений"), (output / "independent-results.csv", "Расчёты · CSV"),
                 (output / "dataset-statistics.csv", "Статистика · CSV"), (output / "stability.csv", "Разброс · CSV"),
                 (output / "comparison.json", "Сравнение · JSON"),
                 (output / "comparison.csv", "Сравнение · CSV"), (output / "report-provenance.json", "Источники отчёта")]
    artifacts += [(output / "references" / name, "Эталон · " + name) for name in references]
    artifact_links = " · ".join(filter(None, (_asset(path, output, label) for path, label in artifacts)))
    source_links = (f'<a href="{GRITSAI}">Gritsai et al., v3</a> · '
                    f'<a href="{LLMTRACE}">Tolstykh et al., v2</a>')
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>Воспроизведение оценок текстовых корпусов</title>
<style>{STYLE}{EXTRA_STYLE}</style><header><div class="wrap"><h1>Воспроизведение оценок текстовых корпусов</h1>
<p>{escape(run.name)} · {escape(config.get("protocol_id", ""))}</p></div></header>
<nav><div class="wrap"><a href="#method">Методика</a><a href="#samples">Данные</a><a href="#results">Результаты</a>
<a href="#comparisons">Отклонения</a><a href="#plots">Рисунки и охват</a><a href="#artifacts">Файлы</a></div></nav>
<main>{notice}<section id="method"><h2>Методика</h2>
<p>В работе Gritsai et al. для каждого корпуса берут из тестовой части 1000 документов поровну из двух классов.
Номера исходных наблюдений в публикации отсутствуют. Этот запуск предусматривает по
<strong>{escape(str(config.get("per_class", "—")))}</strong> документов каждого класса,
разбиение <code>{escape(str(config.get("split", "—")))}</code>, seed <code>{escape(str(config.get("seed", "—")))}</code>.
Идентификаторы и фиксированный порядок находятся в манифестах. Для HC3 и M4 используют английские тексты.
Для LLMTrace анализируются отдельные английский и русский классификационные наборы. Указание о 1000 парах
на модель относится к MAUVE в таблице 4 второй статьи. {source_links}.</p>
<p>RoBERTa-base даёт контекстные векторы токенов. Глобальную PHD оценивают по масштабированию длины
минимального остовного дерева случайных подмножеств облака документа. При α = 1 и наклоне β регрессии
log E по log n оценка d = 1/(1 − β). Оконные оценки образуют TTS. После усреднения по окнам каждый пригодный
документ даёт одно наблюдение. KL<sub>TTS</sub> = |D<sub>KL</sub>(H ∥ M) − D<sub>KL</sub>(M ∥ H)|,
где D<sub>KL</sub>(P ∥ Q) = Σ pᵢ ln(pᵢ/qᵢ). При совпадении направленных дивергенций разность может
обратиться в ноль и для различных распределений.</p>
<p>Multilingual-e5-large кодирует исходный и изменённый текст. Для синонимических замен вероятность выбора
токена равна 0.7. Для изменения порядка предложений применяется доля 0.7. Смещение — косинусное расстояние
1 − (x·y)/(‖x‖‖y‖). Δ<sub>shift</sub> = ln(среднее смещение H / среднее смещение M).
Для KL<sub>shuffle</sub> смещения внутри каждого класса дают вектор весов в порядке манифеста.
После нормализации рассчитывается D<sub>KL</sub>(H ∥ M). Перестановка порядка одного класса способна изменить результат.</p>
<details><summary>Параметры этого запуска</summary><pre>{_json_text(config)}</pre></details>
<p class="links">{" · ".join(method_links)}</p></section>
<section id="samples"><h2>Статистика корпусов</h2><p>G — машинные, H — человеческие тексты.
Для собственных данных длина измеряется в символах Unicode, объёмы указаны в документах.
Объявление полного корпуса, список файлов и фактически доступные разбиения сохраняются в манифесте.</p>
<h3>Исходные корпуса и доступные части</h3>{full_html}<h3>Фактические выборки</h3>{sample_html}
<details><summary>Опубликованные характеристики корпусов · таблица 1 Gritsai et al.</summary>
<p>Объёмы в тысячах воспроизводят округление статьи. HC3 и M4 здесь многоязычны, AuTex объединяет два языка.</p>
{_published_stats()}</details></section>
<section id="results"><h2>Самостоятельно рассчитанные показатели</h2>{_observed_table(refs, observed, smoke)}
<p class="note">Представление таблицы 3. Δ<sub>shift</sub> сохраняет знак формулы §4.3.
Все напечатанные в первой статье числа в этом столбце неотрицательны. Из статьи нельзя установить,
брали ли авторы модуль при подготовке таблицы. В CSV сохранены обе формы, а в сравнении показаны обе трактовки.
Прочерк означает отсутствие оценки. Подчёркивание повторяет пометки коротких текстов для KL<sub>TTS</sub>
у RuATD, AuTex23 Eng и Esp. Для TweepFake в статье стоит прочерк из-за почти всегда нулевого TTS.
В §7 авторы отдельно исключают RuATD, AuTex23 Esp и TweepFake. В полной колонке полужирным выделяются
столько наименьших собственных значений, сколько численных ячеек выделено авторами. Равные значения включены вместе.
Для Δ ранжируются модули, поскольку близость к нулю описывает сходный отклик классов.
Для KL при ранжировании пропущены четыре отмеченных коротких корпуса. Порог выделения в публикации не определён.</p>
<h3>Классификационные корпуса LLMTrace</h3>{_llmtrace_table(names, observed)}
<p class="note">Представление таблицы 2 Tolstykh et al. с собственными результатами.
* В оригинале заголовок обозначает модуль Δ, однако для LLMTrace приведены знаковые числа (§4.2).
Последний столбец следует этой договорённости. Для остальных шести строк приведён модуль.</p></section>
<section id="comparisons"><h2>Сравнение с опубликованными значениями</h2>
<p>Отклонение вычисляется до округления расчёта по значению, напечатанному в статье.
Относительное отклонение равно 100 × |расчёт − публикация| / |публикация| и определено для ненулевой базы.
При близком к нулю эталоне, в частности Δ для LLMTrace EN, даже малая абсолютная разница даёт большой процент.
Для PHD отдельно сравниваются среднее и стандартное отклонение.</p>{_comparison_html(refs, comparisons)}
<p>Смена состава теста и случайной выборки влияет на все оценки. Конкретную версию, состав классов и число
определённых наблюдений можно проверить по каждому корпусу ниже. Для PHD существенны токенизация,
охват длинных текстов и случайные подмножества. Для KL_TTS добавляются окна, интервалы и сглаживание.
Для Δ важны охват словаря и кодирование длинного текста. Для KL_shuffle — сегментация предложений,
фиксированный порядок, нулевые веса и ε. Округление и вычислительная точность ограничивают сравнение малых
разностей. Один запуск позволяет описать отклонение. Разделить вклад этих факторов по нему невозможно.</p></section>
<section id="plots"><h2>Рисунки, происхождение и охват по корпусам</h2>
<p>Во всех рисунках использованы сохранённые наблюдения этого запуска. Число значений указано отдельно
для каждого класса. Рис. 1 расширен с HC3 на остальные корпуса. Рис. 2 и 4 используют одну
форму гистограммы и представлены одной панелью на корпус. Рис. 2 подписывает панель Outfox, тогда как
§7 упоминает GhostBuster. Подпись рис. 4 говорит обо всех наборах, но на нём 15 панелей для 18 строк
таблицы 3. На рис. 3 метка PAN24 встречается дважды. Имена наших панелей однозначно
определены манифестом. Для TweepFake и AuTex23 Esp, исключённых авторами из рис. 3, панели служат
диагностикой. При постоянном или единственном значении показана точка.</p>{dataset_blocks}</section>
<section id="artifacts"><h2>Исследовательские артефакты</h2><p class="links">{artifact_links}</p>
<p>Манифесты, наблюдения, интервалы гистограмм и отдельные SVG доступны в разделе каждого корпуса.</p></section>
</main></html>"""
    target = output / "index.html"
    write_bytes(target, html.encode("utf-8"))
    return target
