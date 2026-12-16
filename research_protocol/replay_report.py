"""Write a self-contained, aggregate-only replay report from the certified snapshot."""

import argparse
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from pipeline.io import canonical, filehash, hexdigest, identifier, lock, read, write_bytes
from .replay_analysis import SCOPES, TOL, VERSION
from .replay_input import PANEL


METRICS = ("kl_tts", "delta", "kl_shuffle")
FEATURES = {"tts": "TTS", "perturbation": "Замена слов", "shuffle": "Перестановка предложений"}
ORIGINS = ("human", "generated")
SCORES = "<th>KL<sub>TTS</sub></th><th>Δ</th><th>KL<sub>shuffle</sub></th>"


def _check(test, reason):
    if not test:
        raise ValueError(reason)


def _label(name, i):
    match = re.fullmatch(r"replay16-([a-z][a-z0-9]{1,6})-80-v1", name)
    key = match[1] if match else None
    if key and re.fullmatch(r"v\d+[a-z]?", key):
        return "V" + key[1:].lstrip("0")
    return key.upper() if key else f"№{i + 1}"


def _load_release(root, name, proof, scores):
    """Use only the three scalar observation fields for drawing. No per-item records in HTML."""
    folder = root / "assessment" / name / "whole"
    summary = (folder / "summary.json").read_bytes()
    raw = (folder / "observations.jsonl").read_bytes()
    _check(proof["run"] == name and hexdigest(summary) == proof["summary"]
           and hexdigest(raw) == proof["observations"], "Assessment SHA mismatch")
    stats = json.loads(summary)
    _check(stats["observations_sha256"] == proof["observations"] and stats["metrics"] == scores,
           "Summary mismatch")
    data = {(scope, field, side): [] for scope in SCOPES for field in FEATURES for side in ORIGINS}
    roster = {side: set() for side in ORIGINS}
    for line in raw.splitlines():
        row = json.loads(line)
        side, language = row["origin"], row["lang"].upper()
        _check(row["official"] is True and row["ordinal"] == 0 and not row["reason"]
               and row["status"] == "ok" and side in ORIGINS and language in {"RU", "EN"},
               "Unexpected observation")
        roster[side].add((language, row["source_id"]))
        for field in FEATURES:
            value = row[field]
            _check(type(value) in (float, int) and math.isfinite(value)
                   and (field == "tts" or 0 <= value <= 2), "Missing or invalid observation")
            data[language, field, side].append(value)
            data["ALL", field, side].append(value)
    _check(roster["human"] == roster["generated"] and len(roster["human"]) == 80, "Pair inventory")
    for scope, n in SCOPES.items():
        s = scores[scope]
        _check(s["n"] == [n, n] and s["n_index"] == n and all(math.isfinite(s[m]) for m in METRICS)
               and all(len(data[scope, k, side]) == n for k in FEATURES for side in ORIGINS),
               "Incomplete release")
    return data


def _delivery(root, name, proof):
    path = root / "checks" / (name + "-delivery.json")
    if not path.is_file():
        return None
    audit = read(path)
    states = audit["states"]
    stages = sum(audit["requests"].values())
    first = sum(audit["first_answer_accepted"].values())
    rejected = states.get("rejected", 0)
    failed = states.get("failed", 0) + states.get("started", 0)
    counts = (stages, first, rejected, failed, audit["attempts"])
    _check(audit["schema"] == 1 and audit["run_id"] == name and audit["documents"] == 80
           and audit["languages"] == {"ru": 40, "en": 40}
           and audit["archive_sha256"] == proof["archive"]
           and all(type(v) is int and v >= 0 for v in counts)
           and first <= stages == states["succeeded"] and stages in (80, 160, 240)
           and audit["attempts"] == stages + rejected + failed
           and rejected == sum(audit["rejections"].values()), "Invalid delivery audit")
    return counts


def _grid(snapshot):
    """Check all six inequalities independently of saved winner flags, before rounding."""
    names = snapshot["names"]
    cells = {(c["ru"], c["en"]): c for c in snapshot["cells"]}
    _check(len(cells) == len(snapshot["cells"]) == len(names)**2
           and cells.keys() == {(i, j) for i in names for j in names}
           and snapshot["comparison_tolerance"] == TOL, "Incomplete grid")
    for (i, j), c in cells.items():
        _check(c["n"] == 80 and c["abs_delta"] == abs(c["delta"])
               and all(math.isfinite(c[k]) for k in (*METRICS, "common_kl_tts")), "Invalid grid row")
        if i == j:
            ref = snapshot["releases"][i]["ALL"]
            _check(all(math.isclose(c[k], ref[k], rel_tol=TOL, abs_tol=TOL) for k in METRICS),
                   "Grid diagonal differs from release")
        for tts, flag in (("kl_tts", "beats_both"), ("common_kl_tts", "common_beats_both")):
            win = all(c[m] + TOL < cells[a, a][m]
                      for a in (i, j) for m in (tts, "abs_delta", "kl_shuffle"))
            _check(c[flag] is win, "Inconsistent grid comparison")
    return cells


def _scale(samples, field):
    # Equal weight for each release and class. Do not treat repeated H as extra subjects.
    all_values = np.concatenate([d["ALL", field, side] for d in samples.values() for side in ORIGINS])
    low, high = map(float, (all_values.min(), all_values.max()))
    sd = float(all_values.std())
    robust = float(np.diff(np.percentile(all_values, [25, 75]))[0]) / 1.349
    width = max(.9 * min(sd, robust or sd) * 80 ** (-.2), (high - low) / 90)
    width = width or max(abs(low), 1.) * .001
    low, high = low - 3.5 * width, high + 3.5 * width
    if field != "tts":
        low, high = max(low, 0.), min(high, 2.)
    return np.linspace(low, high, 121), width


def _density(x, values, width, bounded):
    """Gaussian density. Reflect cosine distances at 0 and 2, without moving any observations."""
    values = np.asarray(values)
    def kernels(points):
        return np.exp(-.5 * ((x[:, None] - points) / width)**2).mean(axis=1)
    result = kernels(values)
    if bounded:
        result += kernels(-values) + kernels(4. - values)
    return result / (width * math.sqrt(2 * math.pi))


def _plots(samples):
    plots = {name: {} for name in samples}
    for field in FEATURES:
        x, width = _scale(samples, field)
        ys = {(name, scope, side): _density(x, d[scope, field, side], width, field != "tts")
              for name, d in samples.items() for scope in SCOPES for side in ORIGINS}
        peak = 1.06 * max(float(a.max()) for a in ys.values())
        for name in samples:
            for scope in SCOPES:
                traces = [ys[name, scope, side] for side in ORIGINS]
                plots[name][scope, field] = _chart(x, traces, peak, scope, field)
    return plots


def _tick(value):
    return f"{value:.4g}".replace(".", ",").replace("-", "−")


def _chart(x, traces, peak, scope, field):
    label = f"{FEATURES[field]} · {scope}"
    parts = [f'<figure><figcaption>{label}</figcaption><svg viewBox="0 0 450 198" '
             f'role="img" aria-label="{label}, плотности двух классов">']
    for i in range(3):
        y = 160 - 71 * i
        parts.append(f'<path class="grid" d="M56 {y}h360"/><text x="50" y="{y+4}" '
                     f'text-anchor="end">{_tick(i * peak / 2)}</text>')
    for i in (0, 30, 60, 90, 120):
        parts.append(f'<text x="{56+i*3}" y="182" text-anchor="middle">{_tick(x[i])}</text>')
    for side, values in zip(ORIGINS, traces, strict=True):
        points = " ".join(f"{56+i*3},{v}" for i, v in enumerate(np.rint(160-142*values/peak).astype(int)))
        parts.append(f'<polyline class="{side}" points="{points}"/>')
    return "".join(parts) + "</svg></figure>"


def _fmt(number):
    return f"{number:.5f}".replace(".", ",").replace("-", "−")


def _triple(stats):
    return "".join(f"<td>{_fmt(stats[k])}</td>" for k in METRICS)


def _versions(names, labels, releases, plots):
    groups = "".join(f'<th colspan="3">{g} · {n} пар</th>' for g, n in SCOPES.items())
    yield ('<div class="scroll"><table class="main"><thead><tr><th rowspan="2">Версия</th>'
           + groups + '<th rowspan="2">Плотности</th></tr><tr>' + SCORES * 3 + "</tr></thead><tbody>")
    for index, name in enumerate(names):
        label = labels[name]
        yield f'<tr id="run-{index}"><th>{label}</th>'
        for scope in SCOPES:
            yield _triple(releases[name][scope])
        yield (f'<td><a href="#plot-{index}" aria-label="Графики {label}">Открыть ↓</a></td></tr>'
               f'<tr class="plots" id="plot-{index}"><td colspan="11">'
               f'<a class="close" href="#run-{index}">Закрыть ↑</a>'
               f'<strong>{label} · Плотность значений по статьям</strong>'
               '<div class="legend"><span>Человек</span><span>Модель</span></div>'
               '<div class="figures">')
        for scope in SCOPES:
            for field in FEATURES:
                yield plots[name][scope, field]
        yield ('</div><p>По горизонтали — значение признака, по вертикали — плотность. '
               'Площадь под каждой кривой близка к единице. Чем выше кривая, тем больше статей '
               'с близкими значениями. Сглаживание служит только для рисунка.</p></td></tr>')
    yield "</tbody></table></div>"


def _wins(rows):
    own = sum(c["beats_both"] for c in rows)
    common = sum(c["common_beats_both"] for c in rows)
    both = sum(c["beats_both"] and c["common_beats_both"] for c in rows)
    return own, common, both


def _combos(names, labels, cells):
    total = len(names) * (len(names) - 1)
    if not total:
        yield '<p>Завершена одна версия. Для сравнения сочетаний нужна вторая.</p>'
        return
    a, b, joint = _wins(cells.values())
    yield (f'<div class="counts"><div>Замены языка<b>{total}</b></div>'
           f'<div>Своя сетка<b>{a}</b></div><div>Общая сетка<b>{b}</b></div>'
           f'<div>Обе сетки<b>{joint}</b></div></div>')
    yield ('<p>Проверены все направленные сочетания разных версий. Строгий выигрыш означает, '
           'что KL<sub>TTS</sub>, |Δ| и KL<sub>shuffle</sub> ниже, чем у каждой из двух версий '
           'по отдельности на всей панели. Сравнение идёт до округления с допуском 10⁻¹².</p>'
           '<p>У собственной сетки 12 интервалов TTS по диапазону самой пары распределений. '
           'Общая сетка фиксирует 12 интервалов для всех комбинаций текущего снимка. '
           'При добавлении версий её границы могут измениться. Две другие метрики одинаковы на обеих сетках.</p>')
    for ru in names:
        rows = [cells[ru, en] for en in names if ru != en]
        a, b, joint = _wins(rows)
        yield (f'<details><summary>RU {labels[ru]} · все варианты EN'
               f'<span>Своя {a} · общая {b} · обе {joint}</span></summary>'
               '<div class="scroll"><table><thead><tr><th>EN</th>' + SCORES
               + '<th>Общий KL<sub>TTS</sub></th><th>Своя сетка</th><th>Общая сетка</th></tr></thead><tbody>')
        base = cells[ru, ru]
        yield (f'<tr class="base"><th>{labels[ru]}</th>' + _triple(base)
               + f'<td>{_fmt(base["common_kl_tts"])}</td><td colspan="2">Одна версия</td></tr>')
        for c in rows:
            yield f'<tr><th>{labels[c["en"]]}</th>' + _triple(c) + f'<td>{_fmt(c["common_kl_tts"])}</td>'
            for flag in ("beats_both", "common_beats_both"):
                yield '<td class="yes">Выигрыш</td>' if c[flag] else '<td>Нет</td>'
            yield '</tr>'
        yield '</tbody></table></div></details>'


def _audits(names, labels, audits):
    if not any(audits.values()):
        return
    yield ('<h2>Проверка выдачи</h2><p>Задание, начало, продолжение и целая статья учитываются '
           'как отдельные шаги там, где они предусмотрены. Попытки включают повторы. '
           'Прочерк означает, что отдельная проверка ещё не получена.</p>'
           '<div class="scroll"><table><thead><tr><th>Версия</th><th>Шагов</th>'
           '<th>Принято с первого ответа</th><th>Ответов отклонено</th><th>Без ответа</th>'
           '<th>Всего попыток</th></tr></thead><tbody>')
    for name in names:
        yield f'<tr><th>{labels[name]}</th>'
        yield "".join(f"<td>{v}</td>" for v in audits[name]) if audits[name] else '<td colspan="5">—</td>'
        yield '</tr>'
    yield '</tbody></table></div>'


_HEAD = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>SciDat · Сравнение на 80 статьях</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#183346;font:16px/1.5 system-ui,sans-serif}
main{max-width:1260px;margin:auto;padding:28px 3% 60px}header{border-top:5px solid #0c6070;padding-top:16px}
h1,h2{line-height:1.15;letter-spacing:-.03em}h1{font-size:clamp(28px,4vw,46px);margin:10px 0}
h2{font-size:26px;margin:36px 0 12px}p{margin:10px 0 16px;max-width:98ch}a{color:#085978;text-underline-offset:3px}
nav{display:flex;flex-wrap:wrap;gap:16px;font-weight:650}small{font-size:14px;color:#395766}
aside{padding:14px 18px;border-left:4px solid #ad5808;background:#fff2df;color:#643613;margin-top:18px}
.scroll{overflow-x:auto;border:1px solid #ccdade;border-radius:10px;background:white}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px 11px;border-bottom:1px solid #dfe8eb}
th:first-child{text-align:left}thead th{background:#e5edf0}thead tr:first-child th[colspan]{text-align:center}
thead th[colspan]:first-of-type,thead tr:first-child th:nth-child(2){background:#c9e6e5}
.main tbody tr:not(.plots)>td:nth-child(-n+4),.main thead tr+tr th:nth-child(-n+3){background:#eff9f7}
.main tr>*:is(:nth-child(5),:nth-child(8)),.main thead tr+tr th:nth-child(4){border-left:1px solid #ccdade}
.main{min-width:1000px}sub{font-size:.76em}tr:target>th,tbody tr:hover>th{background:#ffefd6}
.plots{display:none}.plots:target{display:table-row}.plots>td{text-align:left;white-space:normal;padding:16px}
.close{float:right}.figures{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
figure{margin:0;border:1px solid #d9e3e7;padding:8px;border-radius:6px}
figcaption{font-size:14px;font-weight:650;margin-bottom:4px}svg{display:block;width:100%}
svg text{font:14px system-ui,sans-serif;fill:#375361}.grid{stroke:#dbe4e6}
polyline{fill:none;stroke-width:3.3;stroke-linejoin:round}.human{stroke:#09639d}
.generated{stroke:#be4500;stroke-dasharray:9 4}.legend{display:flex;gap:20px;margin:10px 0}
.legend span:before{display:inline-block;width:28px;margin-right:6px;vertical-align:middle;content:"";border-top:3px solid #09639d}
.legend span+span:before{border-top:3px dashed #be4500}
.counts{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:8px}
.counts div{padding:14px 16px;background:#e2eef0;border-radius:8px;font-size:14px}
.counts b{display:block;font-size:27px}.yes,.counts div:last-child{background:#d7eee3;color:#0d5037;font-weight:650}
details{border-block-end:1px solid #c8d6db;padding:6px}summary{cursor:pointer;padding:7px;font-weight:650}
summary span{float:right;font-weight:450}.base{background:#e5edf0}footer{margin-top:32px}
@media(max-width:720px){main{padding:16px}summary span{display:block;float:none}table{font-size:13px}}
@media print{body{background:white}main{padding:0}.scroll{overflow:visible}table{font-size:10px}.main{min-width:0}
th,td{padding:4px}figure,.plots{break-inside:avoid}nav{display:none}summary span{float:none;margin-left:10px}}
</style></head><body><main>
<header><small>SciDat &nbsp; / &nbsp; Проверочная серия · 40 RU + 40 EN</small>
<h1>Три метрики на 80 целых статьях</h1>"""


def render(snapshot, samples, audits):
    names = snapshot["names"]
    labels = {name: _label(name, i) for i, name in enumerate(names)}
    cells = _grid(snapshot)
    charts = _plots(samples)
    body = [_HEAD, f'<nav><a href="#runs">Выпуски · {len(names)}</a>'
            f'<a href="#combos">Сочетания · {len(names)*(len(names)-1)}</a></nav></header>',
            '<aside><strong>Предварительные результаты.</strong> Все версии проверены на одних и тех же '
            '80 источниках. Чем больше сочетаний изучено, тем выше шанс найти удачное случайно. '
            'Здесь приведены точечные оценки без поправки на множественные сравнения. '
            'Устойчивость выигрыша нужно проверить на новых документах.</aside>',
            '<h2 id="runs">Одна версия на обоих языках</h2>'
            '<p>Чем меньше оба KL и чем ближе Δ к нулю, тем ближе классы по трём критериям. '
            'ALL пересчитана по всем 80 парам. Противоположные сдвиги RU и EN могут компенсироваться. '
            'В каждой строке можно открыть девять графиков.</p>']
    body.extend(_versions(names, labels, snapshot["releases"], charts))
    body.append('<p><small>KL<sub>TTS</sub> сравнивает распределения среднего значения TTS по статьям. '
                'Δ — логарифм отношения средних сдвигов при замене слов у человека и модели. '
                'Отрицательное значение означает больший средний сдвиг у модели. '
                'KL<sub>shuffle</sub> — индексный показатель по 128 независимым перестановкам. '
                'Кривые показывают распределения исходных измерений. По ним нельзя напрямую считать метрики.</small></p>'
                '<h2 id="combos">Разные версии для RU и EN</h2>')
    body.extend(_combos(names, labels, cells))
    body.extend(_audits(names, labels, audits))
    body.append('<footer><small>В пределах каждого признака оси линейны и одинаковы для всех версий, '
                'классов и языков снимка. Гауссово сглаживание с общей шириной по правилу Сильвермана '
                'для 80 наблюдений, с нижней границей в 1/90 общего размаха. Для косинусных расстояний '
                'применено отражение на границах 0 и 2. Сглаживание не участвует в расчёте трёх метрик.'
                '</small></footer></main></body></html>')
    return "".join(body).encode("utf-8")


def launch(root):
    root = Path(root).resolve(strict=True)
    folder = root / "assessment" / VERSION
    latest, output = folder / "latest.json", folder / "report.html"
    with lock(folder / ".report.lock"):
        raw = latest.read_bytes()
        snapshot = json.loads(raw)
        names = [identifier(k) for k in snapshot["names"]]
        tag = hexdigest(canonical(names))
        _check(snapshot["version"] == VERSION and snapshot["panel"] == PANEL and snapshot["n"] == 80
               and names and len(names) == len(set(names)) and snapshot["snapshot"] == tag
               and set(names) == set(snapshot["releases"]) == set(snapshot["provenance"]),
               "Invalid replay manifest")
        _check(read(folder / "snapshots" / tag / "results.json") == snapshot,
               "Latest analysis differs from sealed snapshot")
        samples, audits = {}, {}
        for name in names:
            proof = snapshot["provenance"][name]
            samples[name] = _load_release(root, name, proof, snapshot["releases"][name])
            audits[name] = _delivery(root, name, proof)
        html = render(snapshot, samples, audits)
        _check(filehash(latest) == hexdigest(raw), "Replay analysis changed during report build")
        write_bytes(output, html)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    os.umask(0o077)
    result = launch(cli.parse_args().root)
    print("report.html", result.stat().st_size, filehash(result), flush=True)
