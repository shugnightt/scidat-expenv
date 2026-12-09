"""Scientific figures derived from archived document observations and cohort membership."""
import csv
import io

from .io import read, write_bytes
from .profiling import span


SCOPES = ("ALL", "RU", "EN")
ORIGINS = ("human", "generated")
COLORS = {"human": "#27678e", "generated": "#b65236"}
LABELS = {"human": "Исходники", "generated": "Генерации"}
CHART_FILES = ("tts-distributions.svg", "phd-distributions.svg", "mle-distributions.svg",
               "semantic-shifts.svg", "document-lengths.svg")


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _empty(ax, text="Нет пригодных пар"):
    ax.text(.5, .5, text, ha="center", va="center", transform=ax.transAxes, color="#586a75")


def _legend(ax):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=COLORS[o], alpha=.8, label=LABELS[o]) for o in ORIGINS],
              frameon=False, loc="best", fontsize=9)


def _observations(members, documents):
    """Take both documents of each pair retained by the recorded analysis."""
    by_key = {(r["source_id"], r["origin"]): r for r in documents}
    groups = {scope: {origin: [] for origin in ORIGINS} for scope in SCOPES}
    for m in members:
        if m["status"] != "ok":
            continue
        for origin in ORIGINS:
            row = by_key[m["source_id"], origin]
            if row["status"] != "ok" or row["lang"] != m["lang"]:
                raise ValueError(f"Inconsistent chart observation for {m['source_id']}/{origin}")
            groups["ALL"][origin].append(row)
            groups[m["lang"].upper()][origin].append(row)
    return groups


def _tts(histogram, summary):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    fig = Figure(figsize=(11.4, 3.7), layout="constrained")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for ax, scope in zip(axes, SCOPES):
        rows = sorted((r for r in histogram if r["scope"] == scope), key=lambda r: int(r["bin"]))
        n = summary[scope]["n_pairs"]
        ax.set_title(f"{scope}   ·   {n} пар")
        ax.set_xlabel("Среднее TTS статьи")
        if not n:
            _empty(ax)
            continue
        if not rows:
            raise ValueError(f"Missing TTS histogram for {scope}")
        edges = [float(r["left"]) for r in rows] + [float(rows[-1]["right"])]
        for origin in ORIGINS:
            counts = [int(r[origin + "_count"]) for r in rows]
            if sum(counts) != n:
                raise ValueError(f"TTS histogram disagrees with pair count for {scope}/{origin}")
            color = COLORS[origin]
            heights = [count / n for count in counts]
            ax.stairs(heights, edges, color=color, fill=True, alpha=.15)
            ax.stairs(heights, edges, color=color, linewidth=1.9)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Доля статей")
    _legend(axes[0])
    return fig


def _mle_full_range(ax, groups, pooled, cutoff):
    """Show every document, including observations beyond the detail panel."""
    import numpy as np
    ax.set_title("Полный диапазон")
    for index, scope in enumerate(SCOPES):
        for origin, side in zip(ORIGINS, (-1, 1)):
            values = [float(row["mle"]) for row in groups[scope][origin] if row["mle"] != ""]
            # Horizontal separation carries no numeric value. Preserve document order.
            offset = np.linspace(.07, .31, len(values))
            ax.scatter(index + side * offset, values, color=COLORS[origin], alpha=.7,
                       s=11, linewidths=0, zorder=3)
    ax.set_xticks(range(3), SCOPES)
    ax.set_xlim(-.6, 2.6)
    ax.set_ylim(0, 1.11 * max(pooled))
    ax.axhline(cutoff, color="#677780", linewidth=1, linestyle="--")
    ax.annotate(f"Максимум {max(pooled):.2f}".replace(".", ","), xy=(0, max(pooled)),
                xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xlabel(f"Выше пунктира — {sum(v > cutoff for v in pooled)} из {len(pooled)}")
    ax.set_ylabel("MLE статьи")


def _dimensions(groups, metric):
    import numpy as np
    from matplotlib.figure import Figure
    pooled = [float(row[metric]) for origin in ORIGINS for row in groups["ALL"][origin] if row[metric] != ""]
    std = np.std(pooled, ddof=1) if len(pooled) >= 2 else 0.
    bandwidth = std * len(pooled) ** (-.2) if std else 0.
    detail_limits = None
    if metric == "mle" and pooled:
        fig = Figure(figsize=(11.8, 4.35), layout="constrained")
        ax, full = fig.subplots(1, 2, width_ratios=(1.4, 1))
        q1, q3, cutoff = np.percentile(pooled, (25, 75, 95))
        # Silverman's robust scale avoids one remote tail stretching every violin.
        # If IQR vanishes, draw observations instead of estimating a smooth density.
        bandwidth = .9 * min(std, (q3 - q1) / 1.349) * len(pooled) ** (-.2)
        padding = max(.06 * (cutoff - min(pooled)), .02 * cutoff)
        detail_limits = (max(0., min(pooled) - padding), cutoff)
        ax.set_title(f"До 95-го процентиля · {cutoff:.2f}".replace(".", ","))
        _mle_full_range(full, groups, pooled, cutoff)
    else:
        fig = Figure(figsize=(9.0, 3.9), layout="constrained")
        ax = fig.subplots()
    densities = []
    for index, scope in enumerate(SCOPES):
        for origin, side in zip(ORIGINS, (-1, 1)):
            values = np.array([float(row[metric]) for row in groups[scope][origin] if row[metric] != ""])
            if not len(values):
                continue
            if len(values) >= 3 and np.ptp(values) > 0 and bandwidth > 0:
                lo, hi = max(0., values.min() - 2*bandwidth), values.max() + 2*bandwidth
                if detail_limits is not None:
                    lo, hi = max(lo, detail_limits[0]), min(hi, detail_limits[1])
                if lo < hi:
                    grid = np.linspace(lo, hi, 192)
                    diff = (grid[:, None] - values) / bandwidth
                    density = np.exp(-.5 * diff**2).mean(axis=1)
                    densities.append((index, side, grid, density, origin))
            else:
                ax.scatter(np.full(len(values), index + .23 * side), values,
                           s=24, color=COLORS[origin], zorder=3)
            q1, median, q3 = np.quantile(values, (.25, .5, .75))
            center = index + .065 * side
            ax.plot([center, center], [q1, q3], color="#263947", linewidth=3,
                    solid_capstyle="round", zorder=4)
            ax.scatter([center], [median], s=24, facecolors="white", edgecolors="#263947", zorder=5)
    # One bandwidth and one width scale for ALL/RU/EN and both origins.
    peak = max((d.max() for _, _, _, d, _ in densities), default=0.)
    for index, side, grid, density, origin in densities:
        if peak:
            ax.fill_betweenx(grid, index, index + side * .37 * density / peak,
                             color=COLORS[origin], alpha=.75)
    if not pooled:
        _empty(ax)
    ax.set_xticks(range(3), [f"{s}   ·   {len(groups[s]['human'])} пар" for s in SCOPES])
    ax.set_xlim(-.65, 2.65)
    upper = max((grid[-1] for _, _, grid, _, _ in densities), default=0.)
    if detail_limits is not None:
        ax.set_ylim(*detail_limits)
    else:
        ax.set_ylim(0, max(17. if metric == "phd" else 1., 1.06 * max(upper, max(pooled, default=0.))))
    ax.set_ylabel(f"{metric.upper()} статьи")
    _legend(ax)
    return fig


def _shifts(groups, summary):
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    fig = Figure(figsize=(10.2, 7.1), layout="constrained")
    axes = fig.subplots(3, 2, sharex="col", sharey="col")
    for j, (metric, label) in enumerate((("perturbation", "Замена синонимами"),
                                         ("shuffle", "Перестановка предложений"))):
        pooled = [float(r[metric]) for o in ORIGINS for r in groups["ALL"][o]]
        edges = None
        if pooled:
            lo, hi = min(pooled), max(pooled)
            if lo == hi:
                lo, hi = max(0., lo - .005), min(2., hi + .005)
            edges = np.linspace(lo, hi, summary["ALL"]["bins"] + 1)
        for i, scope in enumerate(SCOPES):
            ax = axes[i, j]
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(f"{scope}   ·   {label}")
            if not j:
                ax.set_ylabel("Статей")
            if i == len(SCOPES) - 1:
                ax.set_xlabel("Косинусное расстояние E5")
            if not groups[scope]["human"]:
                _empty(ax)
                continue
            for origin in ORIGINS:
                values = [float(r[metric]) for r in groups[scope][origin]]
                counts, _ = np.histogram(values, bins=edges)
                ax.stairs(counts, edges, fill=True, alpha=.16, color=COLORS[origin])
                ax.stairs(counts, edges, color=COLORS[origin], linewidth=1.7)
                mean = summary[scope][f"{metric}_{origin}_mean"]
                if mean is not None:
                    ax.axvline(mean, color=COLORS[origin], linestyle="--", linewidth=1.3)
    _legend(axes[0, 0])
    return fig


def _lengths(cohort):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9.4, 4.15), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    pairs = [r for r in cohort if r["status"] == "ok" and r["source_chars"] > 0]
    limit = max((max(r["source_chars"], r["generated_chars"]) for r in pairs), default=1000) / 1000 * 1.07
    for ax, lang in zip(axes, ("ru", "en")):
        scoped = [r for r in pairs if r["lang"] == lang]
        ax.fill_between([0, limit], [0, .8*limit], [0, 1.2*limit], color="#dae7da", alpha=.85)
        ax.plot([0, limit], [0, limit], color="#476850", linestyle="--", linewidth=1.5)
        if scoped:
            ax.scatter([r["source_chars"]/1000 for r in scoped], [r["generated_chars"]/1000 for r in scoped],
                       color="#273f64", alpha=.65, s=18, linewidths=0)
        else:
            _empty(ax, "Нет полных статей")
        ax.set(xlabel="Длина исходника, тыс. символов", xlim=(0, limit), ylim=(0, limit),
               title=f"{lang.upper()}   ·   {len(scoped)} пар")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Длина генерации, тыс. символов")
    return fig


def render_charts(result_dir, output_dir):
    import matplotlib as mpl
    summary = {row["scope"]: row for row in read(result_dir / "tables/summary.json")}
    members = _csv(result_dir / "tables/memberships.csv")
    groups = _observations(members, _csv(result_dir / "tables/documents.csv"))
    histogram = _csv(result_dir / "tables/histogram.csv")
    cohort = read(result_dir / "cohort.json")
    for scope in SCOPES:
        if len(groups[scope]["human"]) != summary[scope]["n_pairs"]:
            raise ValueError(f"Chart membership disagrees with summary for {scope}")
    document_sources = ["tables/documents.csv", "tables/memberships.csv"]
    dimensions_caption = ("Слева показаны исходники, справа — генерации. Белая точка обозначает медиану, "
                          "тёмная черта — интервал от 25-го до 75-го процентиля. "
                          "Для сглаживания обеих групп и всех срезов использована общая ширина ядра. "
                          "При числе значений меньше трёх или постоянном значении показаны точки.")
    figures = [
        ("Распределение средних TTS по статьям",
         "Каждая статья даёт одно среднее по окнам. Высота ступени — доля статей соответствующего происхождения "
         "в сохранённом интервале. Границы интервалов совпадают с расчётом KL и JSD для каждого среза.",
         ["tables/histogram.csv", "tables/summary.json"], lambda: _tts(histogram, summary)),
        ("Глобальная PHD по статьям", dimensions_caption, document_sources, lambda: _dimensions(groups, "phd")),
        ("MLE по статьям",
         ("На левой панели шкала увеличена до общего 95-го процентиля MLE всех исходников и генераций. "
         "В каждой паре половин исходники слева, генерации справа. Белая точка — медиана, черта — "
         "межквартильный интервал по всем значениям группы. Ширина ядра сглаживания общая и учитывает "
         "межквартильный размах. Справа каждая точка обозначает статью в полном диапазоне. "
         "Пунктир отмечает границу увеличения. Все наблюдения включены в статистики."
          if groups["ALL"]["human"] else "Нет пригодных пар для распределения MLE."),
         document_sources, lambda: _dimensions(groups, "mle")),
        ("Семантические сдвиги после преобразований",
         "Каждая статья даёт одно расстояние для каждого преобразования. Штрихи отмечают средние. "
         "Внутри столбца границы интервалов и шкалы общие для трёх срезов.",
         [*document_sources, "tables/summary.json"], lambda: _shifts(groups, summary)),
        ("Соответствие длины генерации исходнику",
         "Каждая точка — полная статья до балансировки языков. Диагональ соответствует равной длине, "
         "зелёная полоса — диапазону 80–120% длины исходника.",
         ["cohort.json"], lambda: _lengths(cohort)),
    ]
    output = []
    style = {"svg.fonttype": "none", "svg.hashsalt": "scidat-report-v2", "font.family": "DejaVu Sans",
             "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8796a0",
             "axes.labelcolor": "#253947", "text.color": "#1b3441", "axes.titleweight": "semibold",
             "xtick.color": "#405764", "ytick.color": "#405764", "axes.grid": True,
             "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": "#e0e7ea", "grid.linewidth": .6}
    with mpl.rc_context(style):
        for name, (title, caption, sources, make) in zip(CHART_FILES, figures):
            with span("report.plot.svg_save", metric=name.removesuffix(".svg")):
                fig = make()
                data = io.BytesIO()
                fig.savefig(data, format="svg", metadata={"Date": None, "Title": title, "Description": caption})
                write_bytes(output_dir / name, data.getvalue())
            output.append({"filename": name, "title": title, "caption": caption, "sources": sources})
    return output
