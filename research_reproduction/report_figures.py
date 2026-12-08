"""Rebuild per-corpus figures from archived observations, without loading encoders."""
import io
from math import isfinite

import numpy as np

from pipeline.io import table, write_bytes
from pipeline.report_charts import COLORS


CLASSES = ("human", "machine")
COLOURS = {"human": COLORS["human"], "machine": COLORS["generated"]}
LABELS = {"human": "Human", "machine": "Machine"}
FIGURES = ("figure1-shifts", "figure2-4-tts", "figure3-phd")


def _values(documents, field):
    groups = {label: [] for label in CLASSES}
    for row in documents:
        value = row.get(field)
        if value is not None:
            if type(value) not in (float, int) or not isfinite(value):
                raise ValueError(f"Invalid observation: {row.get('id')} / {field}")
            groups[row["label"]].append(value)
    return {key: np.asarray(values, dtype=float) for key, values in groups.items()}


def _legend(ax, groups):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=COLOURS[key], alpha=.75,
                             label=f"{LABELS[key]} · n = {len(groups[key])}") for key in CLASSES],
              frameon=False, loc="best")


def _histogram(ax, groups, *, field, axis_label, fraction, bins, audit, prescribed_edges=None):
    observed = np.concatenate(list(groups.values()))
    ax.set_xlabel(axis_label)
    ax.set_ylabel("Доля документов класса" if fraction else "Документов")
    if not len(observed):
        ax.text(.5, .5, "Нет определённых значений", ha="center", va="center", transform=ax.transAxes)
        return
    if prescribed_edges is None:
        edges = np.histogram_bin_edges(observed, bins=bins)
    else:
        edges = np.asarray(prescribed_edges, dtype=float)
        if (len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)
                or min(observed) < edges[0] or max(observed) > edges[-1]):
            raise ValueError("Archived TTS histogram edges do not cover the observations")
    for label, values in groups.items():
        counts = np.histogram(values, bins=edges)[0]
        for i, count in enumerate(counts):
            audit.append(dict(field=field, label=label, left=edges[i], right=edges[i + 1],
                              count=int(count), n=len(values), fraction=count/len(values) if len(values) else None))
        if not len(values):
            continue
        heights = counts / len(values) if fraction else counts
        ax.stairs(heights, edges, color=COLOURS[label], fill=True, alpha=.24)
        ax.stairs(heights, edges, color=COLOURS[label], linewidth=1.5)
        if not fraction:
            ax.axvline(np.mean(values), color=COLOURS[label], linestyle="--", linewidth=1.3)
    _legend(ax, groups)


def _violin(ax, groups):
    from scipy.stats import gaussian_kde
    from matplotlib.ticker import MaxNLocator

    # Plot each class only on its side of x=0. Preserve the observed range.
    # A singleton or constant class contributes a point and no invented density.
    bounds = []
    for label, side in zip(CLASSES, (-1, 1)):
        values = groups[label]
        if not len(values):
            continue
        lo, hi = values.min(), values.max()
        bounds.extend((lo, hi))
        if len(values) >= 2 and lo < hi:
            grid = np.linspace(lo, hi, 200)
            density = gaussian_kde(values)(grid)
            ax.fill_betweenx(grid, 0, side * .43 * density / density.max(),
                             color=COLOURS[label], alpha=.68, linewidth=.9)
        else:
            ax.scatter([side * .13], [lo], color=COLOURS[label], s=30)
        q1, median, q3 = np.quantile(values, (.25, .5, .75))
        ax.plot([side * .035] * 2, [q1, q3], color="#243644", lw=3, zorder=4)
        ax.scatter([side * .035], [median], edgecolor="#243644", facecolor="white", s=22, zorder=5)
    if not bounds:
        ax.text(.5, .5, "Нет определённых значений", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([-.22, .22], ["Human", "Machine"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_xlim(-.66, .66)
    ax.set_ylabel("PHD документа")
    _legend(ax, groups)


def render_figures(output, name, documents, *, bins=10, tts_edges=None):
    """Write all three figure types plus the exact histogram counts for plotting."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    if not documents:
        return []
    style = {"svg.fonttype": "none", "svg.hashsalt": "scidat-reproduction-v1",
             "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
             "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
             "axes.labelcolor": "#253947", "text.color": "#1b3441", "grid.color": "#dce4e7",
             "grid.linewidth": .65}
    output.mkdir(parents=True, exist_ok=True)
    audit = []
    with mpl.rc_context(style):
        shifts = Figure(figsize=(10.4, 4.25), layout="constrained")
        for ax, field, title in zip(shifts.subplots(1, 2), ("perturb_shift", "shuffle_shift"),
                                    ("Синонимические замены", "Перестановки предложений")):
            _histogram(ax, _values(documents, field), field=field, axis_label="Косинусное расстояние",
                       fraction=False, bins=10, audit=audit)
            ax.set_title(title)
        tts = Figure(figsize=(8, 4), layout="constrained")
        _histogram(tts.subplots(), _values(documents, "tts"), field="tts",
                   axis_label="Средняя оконная PHD документа", fraction=True, bins=bins,
                   audit=audit, prescribed_edges=tts_edges)
        phd = Figure(figsize=(6, 4.4), layout="constrained")
        _violin(phd.subplots(), _values(documents, "phd"))
        for figure, stem in zip((shifts, tts, phd), FIGURES):
            figure.suptitle(name, fontsize=14, fontweight="semibold")
            buffer = io.BytesIO()
            figure.savefig(buffer, format="svg", metadata={"Date": None, "Title": f"{name} · {stem}"})
            write_bytes(output / (stem + ".svg"), buffer.getvalue())
    table(output / "histograms.csv", ("field", "label", "left", "right", "count", "n", "fraction"), audit)
    return [output / (stem + ".svg") for stem in FIGURES]
