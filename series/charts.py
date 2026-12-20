"""Render standalone SVGs from the accepted observations and their metric tables."""
from html import escape
import io
import math
import re
from xml.etree import ElementTree

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from pipeline import report_charts as charts

STYLE = {
    'svg.fonttype': 'none', 'svg.hashsalt': 'scidat-report-v2', 'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#8796a0',
    'axes.labelcolor': '#253947', 'text.color': '#1b3441', 'axes.titleweight': 'semibold',
    'xtick.color': '#405764', 'ytick.color': '#405764', 'axes.grid': True, 'axes.grid.axis': 'y',
    'axes.axisbelow': True, 'grid.color': '#e0e7ea', 'grid.linewidth': .6,
}
SCOPES = charts.SCOPES
ORIGINS = charts.ORIGINS

PANELS = {'tts': 3, 'phd': 1, 'shifts': 6, 'length': 3}


def captions(kind):
    if kind not in ('whole', 'segment'):
        raise ValueError('Expected whole or segment')
    article = kind == 'whole'
    plural = 'статей' if article else 'сегментов'
    scope = 'по статьям' if article else 'по сегментам'
    item = 'Каждая статья даёт' if article else 'Каждый сегмент даёт'
    return {
        'tts': (f'Распределение средних TTS {scope}',
                f'{item} одно среднее по окнам. Высота ступени показывает долю {plural} в интервале. '
                'Для каждого среза показаны те же 12 интервалов, что и при расчёте KL, без добавления псевдочастот.'),
        'phd': (f'Глобальная PHD {scope}',
                'Слева в каждой группе показаны исходники, справа — генерации. Белая точка обозначает медиану, '
                'тёмная черта — интервал от 25-го до 75-го процентиля. Ширина ядра сглаживания общая для всех групп.'),
        'shifts': ('Семантические сдвиги после преобразований',
                   f'{item} одно косинусное расстояние для каждого преобразования. Пунктир отмечает среднее. '
                   'В каждом столбце интервалы и шкалы общие для ALL, RU и EN.'),
        'length': ('Соответствие длины генерации исходнику' if article else 'Длина парных сегментов',
                   ('Каждая точка обозначает одну пару статей. ' if article else
                    'Каждая точка обозначает пару сегментов с одинаковым номером внутри пары статей. '
                    'Для детализации шкалы начинаются вблизи 2 000 символов. ') +
                   'На диагонали длины равны. Зелёная полоса соответствует длине машинного текста '
                   'от 80 до 120% длины человеческого.'),
    }


def _pair_rows(rows, kind):
    grouped = {}
    languages = {}
    for r in rows:
        i, j, lang, side = r['parent_id'], r['ordinal'], r['lang'], r['origin']
        if not isinstance(i, str) or not i or type(j) is not int or j < 0 or (j == 0) != (kind == 'whole'):
            raise ValueError(f'Wrong observation unit {i}/{j} for {kind}')
        if lang not in ('ru', 'en') or languages.setdefault(i, lang) != lang or side not in ORIGINS:
            raise ValueError(f'Invalid class or inconsistent parent language for {i}/{j}')
        pair = grouped.setdefault((i, j), {})
        if side in pair or r['status'] != 'ok':
            raise ValueError(f'Duplicate or ineligible observation {i}/{j}/{side}')
        if not all(math.isfinite(r[k]) for k in ('tts', 'perturbation', 'shuffle', 'chars')):
            raise ValueError(f'Incomplete chart measurements for {i}/{j}/{side}')
        if type(r['chars']) is not int or r['chars'] <= (2000 if j else 0):
            raise ValueError(f'Invalid length for {i}/{j}/{side}')
        pair[side] = dict(r, phd=r['phd'] if r['phd'] is not None else '')
    groups = {s: {o: [] for o in ORIGINS} for s in SCOPES}
    for (i, j), pair in sorted(grouped.items()):
        if set(pair) != set(ORIGINS):
            raise ValueError(f'Unpaired observation {i}/{j}')
        for scope in (languages[i].upper(), 'ALL'):
            for origin in ORIGINS:
                groups[scope][origin].append(pair[origin])
    return groups


def _chart_data(groups, stats):
    summary, histogram = {}, []
    for scope, cohort in groups.items():
        numbers = stats[scope.lower()]
        n = len(cohort['human'])
        if n != numbers['n'] or len({r['parent_id'] for r in cohort['human']}) != numbers['parents']:
            raise ValueError(f'Chart coverage differs from server for {scope}')
        row = summary[scope] = dict(n_pairs=n, bins=12)
        if not n:
            continue
        edges = np.asarray(numbers['edges'], dtype=float)
        if edges.shape != (13,) or not np.isfinite(edges).all() or not (np.diff(edges) > 0).all():
            raise ValueError(f'Expected 13 increasing TTS boundaries for {scope}')
        counts = {}
        for j, origin in enumerate(ORIGINS):
            # Histogram heights are display coordinates on the frozen server grid.
            counts[origin] = numbers['counts'][j]
            observed = np.histogram([r['tts'] for r in cohort[origin]], bins=edges)[0]
            if sum(counts[origin]) != n or not np.array_equal(observed, counts[origin]):
                raise ValueError(f'Incomplete TTS coverage in {scope}/{origin}')
            for field, column in [('perturbation', 'syn'), ('shuffle', 'shuffle')]:
                value = numbers[column][j]
                if not math.isfinite(value):
                    raise ValueError(f'Missing mean position for {scope}/{origin}/{field}')
                row[f'{field}_{origin}_mean'] = value
        for i in range(12):
            histogram.append(dict(scope=scope, bin=i, left=edges[i], right=edges[i+1],
                                  human_count=counts['human'][i], generated_count=counts['generated'][i]))
    return summary, histogram


def ru_pairs(n):
    word = 'пар' if 11 <= n % 100 <= 14 else {1: 'пара', 2: 'пары', 3: 'пары', 4: 'пары'}.get(n % 10, 'пар')
    return f'{n} {word}'


def _lengths(groups, kind):
    fig = Figure(figsize=(11.4, 4.2), layout='constrained')
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    lo = 1.98 if kind == 'segment' else 0.
    hi = max((r['chars'] for o in ORIGINS for r in groups['ALL'][o]), default=3000) / 1000
    hi += .07 * (hi - lo)
    for ax, scope in zip(axes, SCOPES, strict=True):
        x, y = [np.array([r['chars'] for r in groups[scope][o]]) / 1000 for o in ORIGINS]
        if not len(x):
            charts._empty(ax)
        ax.fill_between([lo, hi], [.8*lo, .8*hi], [1.2*lo, 1.2*hi], color='#dae7da', alpha=.85)
        ax.plot([lo, hi], [lo, hi], color='#476850', linestyle='--', linewidth=1.5)
        ax.scatter(x, y, color='#273f64', alpha=.48, s=12, linewidths=0)
        ax.set(xlabel='Длина исходника, тыс. символов', xlim=(lo, hi), ylim=(lo, hi),
               title=f'{scope}   ·   {ru_pairs(len(x))}')
        ax.set_aspect('equal', adjustable='box')
    axes[0].set_ylabel('Длина генерации, тыс. символов')
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    return fig


def _svg(fig, key, kind, title, caption):
    stream = io.BytesIO()
    fig.savefig(stream, format='svg', metadata={'Date': None, 'Title': title, 'Description': caption})
    raw = stream.getvalue().decode('utf-8')
    raw = raw[raw.index('<svg '):]
    # Namespace Matplotlib references so multiple inline figures can coexist.
    prefix = f'scidat-{kind}-{key}'
    raw = re.sub(r'(id="|href="#|url\(#)([\w.:-]+)', rf'\1\2-{prefix}', raw)
    raw = raw.replace('<svg ', f'<svg id="{prefix}" role="img" aria-label="{escape(title)}" ', 1)
    raw = raw.replace('type="text/css">*{', f'type="text/css">#{prefix} *' + '{')
    tree = ElementTree.fromstring(raw)
    ids = [e.get('id') for e in tree.iter() if e.get('id')]
    if len(set(ids)) != len(ids) or sum(v.startswith('axes_') for v in ids) != PANELS[key]:
        raise ValueError(f'Unexpected SVG panels for {key}')
    refs = set(re.findall(r'(?:href="#|url\(#)([\w.:-]+)', raw))
    if refs.difference(ids):
        raise ValueError(f'Unresolved SVG references for {key}')
    return raw


def figures(observations, stats, kind):
    """Return UTF-8 SVG strings keyed by tts, phd, shifts, length."""
    meta = captions(kind)
    groups = _pair_rows(observations, kind)
    summary, histogram = _chart_data(groups, stats)
    make = {
        'tts': lambda: charts._tts(histogram, summary),
        'phd': lambda: charts._dimensions(groups, 'phd'),
        'shifts': lambda: charts._shifts(groups, summary),
        'length': lambda: _lengths(groups, kind),
    }
    output = {}
    labels = [f'{s}   ·   {ru_pairs(summary[s]["n_pairs"])}' for s in SCOPES]
    with mpl.rc_context(STYLE):
        for key, build in make.items():
            fig = build()
            if key == 'tts':
                for ax, label in zip(fig.axes, labels, strict=True):
                    ax.set_title(label)
                    if kind == 'segment':
                        ax.set_xlabel('Среднее TTS сегмента')
                if kind == 'segment':
                    fig.axes[0].set_ylabel('Доля сегментов')
            if key == 'phd':
                fig.axes[0].set_xticks(range(len(labels)), labels)
                if kind == 'segment':
                    fig.axes[0].set_ylabel('PHD сегмента')
            if key == 'shifts' and kind == 'segment':
                for ax in fig.axes[::2]:
                    ax.set_ylabel('Сегментов')
            output[key] = _svg(fig, key, kind, *meta[key])
    return output
