"""Render scientific and technical benchmarks from their frozen observations."""
from html import escape
from statistics import median

from pipeline.io import filehash, read, save, table, write_bytes
from pipeline.report import STYLE, file_link, html_table
from .experiment import PACKAGE, frozen_summary
from .report import (_asset, _comparisons, _comparison_html, _dataset_section, _flat, _num, _reference,
                     _stats, STABILITY_FIELDS)
from .targets import calibration, METRICS


def _show(rows, fields, labels):
    def cell(value):
        if type(value) in (float,int):
            return _num(value)
        return "—" if value is None else escape(str(value))
    return html_table(labels, [[cell(r.get(k)) for k in fields] for r in rows], "")


def render(run, output):
    summary, cfg = frozen_summary(run), read(run/"config.json")
    tracks = summary["datasets"]
    refs = _reference("table3.csv") + _reference("llmtrace-table2.csv")
    by_id = {r["dataset"]:r for r in refs}
    sizes, samples = _stats(refs,tracks,"sample")
    table(output/"dataset-statistics.csv",samples[0].keys(),samples)
    stats_rows, controls, comparable = [], [], {}
    descriptive = []
    for slug,ref in by_id.items():
        entry = tracks.get(slug,{})
        m = entry.get("metrics",{})
        hist = m.get("tts_histogram",{}).get("profiles",[])
        for i,alpha in enumerate((.5,1e-6)):
            stats_rows.append({"dataset":slug,"scope":"ALL","profile":"tts","alpha":alpha,
                               "metric":"kl_tts","value":hist[i]["value"] if hist else None})
        for metric in ("delta_shift","kl_shuffle"):
            for name in cfg["measurement"]["shift_profiles"]:
                value = entry.get("shift_profiles",{}).get(name,{}).get(metric)
                stats_rows.append({"dataset":slug,"scope":"ALL","profile":name,"alpha":None,"metric":metric,"value":value})
            for name,row in entry.get("common_controls",{}).get(metric,{}).items():
                controls.append({"dataset":slug,"metric":metric,"profile":name,"main":row["main"],"control":row["control"],
                                 "n_h":row["coverage"]["human"],"n_g":row["coverage"]["machine"]})
        for lang,d in entry.get("language_metrics",{}).items():
            obs = m if d.get("same_as")=="ALL" else d["metrics"]
            for metric in METRICS:
                stats_rows.append({"dataset":slug,"scope":lang.upper(),"profile":"main",
                                   "alpha":.5 if metric=="kl_tts" else None,"metric":metric,"value":obs.get(metric)})
        for label in ("human","machine"):
            for metric in ("mle","phd"):
                obs = m.get(metric+"_"+label,{})
                descriptive.append(dict(dataset=slug,label=label,metric=metric,**{k:obs.get(k) for k in
                                        ("n","mean","std","median","max")}))
        close = {**m, **entry.get("shift_profiles",{}).get("public_512",{})}
        # Author histogram settings are unknown; both SciDat configurations are identified.
        close["kl_tts"] = hist[1]["value"] if hist else None
        if "public_512" not in entry.get("shift_profiles",{}):
            close.update(delta_shift=None,delta_shift_abs=None,kl_shuffle=None)
        comparable[slug] = _flat(close)
    fieldsets = [(stats_rows,"independent-results.csv",("dataset","scope","metric","profile","alpha","value")),
                 (controls,"common-controls.csv",("dataset","metric","profile","main","control","n_h","n_g")),
                 (descriptive,"topology.csv",("dataset","label","metric","n","mean","std","median","max"))]
    for rows,name,fields in fieldsets:
        table(output/name,fields,rows)
    comparison = _comparisons(refs,comparable,tracks,cfg["mode"]=="smoke")
    for row in comparison:
        row["profile"] = ("public_512" if row["metric"] in {"delta_shift","kl_shuffle"} else
                          "scidat_tts_alpha_1e-6" if row["metric"]=="kl_tts" else "full_phd")
        row["language_scope"] = "/".join(tracks.get(row["dataset"],{}).get("statistics",{}).get("sample",{}).get("by_language",{}))
    table(output/"comparison.csv",comparison[0].keys(),comparison)
    save(output/"comparison.json",comparison)
    calibration_rows = calibration(summary)
    save(output/"calibration-preview.json", {"status":"before_archive_verification","metrics":calibration_rows})
    statuses = [{"dataset":s, "metric":m, **row} for m,item in calibration_rows.items()
                for s,row in item["observations"].items()]
    table(output/"coverage.csv",("dataset","metric","value","n_h","n_g","selected_h","selected_g","indexed_h","indexed_g","reason"),statuses)
    medians = []
    for name in sorted({r["profile"] for r in stats_rows}):
        for metric in METRICS:
            for alpha in ((.5,1e-6) if metric=="kl_tts" else (None,)):
                eligible = (set(calibration_rows[metric]["included"]) if metric=="kl_tts" else
                            {slug for slug,e in tracks.items() if e.get("statistics",{}).get("selection_scope")
                             in {"full_bilingual","full_monolingual"} and all(
                                 e["statistics"]["sample"]["by_label"].get(c)==500 for c in ("human","machine"))})
                subset = [r for r in stats_rows if r["scope"]=="ALL" and r["metric"]==metric and r["profile"]==name
                          and r["dataset"] in eligible and r["alpha"]==alpha and r["value"] is not None]
                if subset:
                    medians.append({"profile":name,"metric":metric,"alpha":alpha,"n":len(subset),
                                    "median":median(abs(r["value"]) if metric=="delta_shift" else r["value"] for r in subset),
                                    "tracks":",".join(r["dataset"] for r in subset)})
    table(output/"profile-medians.csv",("profile","metric","alpha","n","median","tracks"),medians)
    sections = [_dataset_section(run,output,ref,tracks.get(ref["dataset"],{}),cfg) for ref in refs]
    table(output/"stability.csv",STABILITY_FIELDS,[row for _,rows in sections for row in rows])
    historical = read(PACKAGE.parent/"pipeline/report-references.json")["rows"]
    html = [f'<!doctype html><html lang="ru"><meta charset="utf-8"><title>Открытый бенчмарк SciDat</title><style>{STYLE}</style>',
            f"<main><h1>Открытый бенчмарк SciDat</h1><p>{escape(run.name)} · {escape(cfg['backend'])} · "
            f"{len(tracks)} из {len(refs)} дорожек в плане.</p>"]
    if cfg["mode"]=="smoke":
        html.append("<p><strong>Техническая фикстура.</strong> Рабочие научные ориентиры недоступны.</p>")
    html.extend(["<h2>Ориентиры основного профиля</h2><p>Медиана дорожек после проверки охвата. "
                 "Файл порогов выпускается отдельно после проверки ZIP и внешней квитанции.</p>",
                 _show([{"metric":k,**v} for k,v in calibration_rows.items()],
                       ("metric","value","reason","n_tracks"),("Метрика","Медиана","Причина пропуска","Дорожек")),
                 "<h2>Исторические ориентиры SciDat из Gritsai</h2>",
                 _show(historical,("label","limit","n_reference_values"),("Метрика","Историческая медиана","Строк")),
                 "<h2>Состав официальных тестов</h2>",sizes,
                 _show(statuses,("dataset","metric","value","n_h","selected_h","n_g","selected_g","reason"),
                       ("Дорожка","Метрика","Оценка","H определено","H выбрано","G определено","G выбрано","Исключение")),
                 "<h2>Профили и распределения</h2><p>Оконная TTS использует полную статью. Оба α применены к одним "
                 "счётчикам. Индексная KL использует медиану 128 выравниваний внутри языков.</p>",
                 _show(stats_rows,("dataset","scope","metric","profile","alpha","value"),
                       ("Дорожка","Язык","Метрика","Профиль","α","Оценка")),
                 "<h2>Медианы вспомогательных профилей</h2>",
                 _show(medians,("profile","metric","alpha","n","median","tracks"),("Профиль","Метрика","α","Дорожек","Медиана","Состав")),
                 "<h2>Контроли на общих текстах</h2>",
                 _show(controls,("dataset","metric","profile","main","control","n_h","n_g"),
                       ("Дорожка","Метрика","Контроль","Основной","Контрольный","H","G")),
                 "<h2>Числа публикаций и приближение к открытому коду</h2><p>Для Δ и индексной KL показан "
                 "public_512 с SaT и адаптацией для RU. Для TTS показан α=10⁻⁶ при неизвестной авторской сетке. "
                 "Исторический порядок документов и полное соответствие оригинальной процедуре не установлены.</p>",
                 _comparison_html(refs,comparison),"<h2>Распределения и участие документов</h2>",
                 "".join(block for block,_ in sections),"<h2>Машинные данные</h2>"])
    html.append(" · ".join(_asset(path,output,path.name) for path in sorted(output.glob("*.csv"))))
    html.append(" · "+file_link(run/"summary.json",output,"Сводка и подписи профилей")+"</main></html>")
    write_bytes(output/"index.html","\n".join(html).encode())
    save(output/"report-provenance.json",{"summary_sha256":filehash(run/"summary.json"),"config_sha256":filehash(run/"config.json"),
         "report_sources":{p.name:filehash(p) for p in (PACKAGE/"benchmark_report.py",PACKAGE/"report.py",PACKAGE/"report_figures.py")},
         "inputs":{p.name:filehash(p) for p in sorted((PACKAGE/"references").glob("*.csv"))}})
