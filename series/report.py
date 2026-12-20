"""Aggregate completed pair measurements before per-batch language balancing.

The input order of parents is the series roster order. Segment ordinals are paired
within each parent, but the shuffle schedule must keep the original document ID
of each side. All JSON records and HTML views use the same validated memberships.
"""
from __future__ import annotations

import base64
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
from statistics import fmean, median

import numpy as np
from scipy.stats import wasserstein_distance

from measurement.statistics import delta_shift, index_shuffle, tts_histogram
from pipeline.io import canonical, hexdigest, save, write_bytes
from pipeline.report import STYLE
from . import charts

SIDES = ("human", "generated")
SCOPES = ("all", "ru", "en")
FIELDS = ("kltts", "delta", "klshuffle", "w1_tts", "w1_syn", "w1_shuffle")
PROTOCOL = dict(bins=12, pseudocount=0.5, shuffle_epsilon=1e-10, alignments=128,
                seed=42, paired_bootstrap=5000, min_segment_chars_exclusive=2000)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(actual, reference, name):
    if actual is None or reference is None:
        _require(actual is reference, f"Missing value mismatch for {name}")
    elif not math.isclose(actual, reference, rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError(f"Independent {name} mismatch: {actual} vs {reference}")


def _pairs(records, parents=None):
    """Keep complete pairs only. Missing observations never enter just one metric."""
    segment = parents is not None
    groups, seen, dropped = {}, set(), []
    for r in records:
        origin, lang = r["origin"], r["lang"]
        parent = r["parent_id"] if segment else r["source_id"]
        ordinal = r["ordinal"] if segment else 0
        doc = r.get("segment_id", r["source_id"]) if segment else parent
        _require(all(isinstance(x, str) and x for x in (doc, parent)), "Missing article/segment key")
        _require(origin in SIDES and lang in ("ru", "en"), "Unknown class or language")
        _require(type(ordinal) is int and (not segment or ordinal > 0), "Invalid segment ordinal")
        if segment and parent in parents:
            _require(parents[parent] == lang, "Segment language differs from parent")
        group = groups.setdefault((parent, ordinal), {})
        _require((doc, origin) not in seen and origin not in group, f"Duplicate measurement {doc}/{origin}")
        seen.add((doc, origin))
        trace = r.get("perturbation_trace") or {}
        tokens = (r.get("window_coverage") or {}).get("n_tokens")
        group[origin] = dict(source_id=doc, parent_id=parent, ordinal=ordinal,
                             origin=origin, lang=lang, status=r["status"], reason=r.get("reason"),
                             text_sha256=r.get("text_sha256"), chars=r.get("chars"),
                             words=r.get("words"), tokens=r.get("tokens", tokens),
                             **{k: r.get(k) for k in ("tts", "phd", "perturbation", "shuffle")},
                             **{k: r.get(k, trace.get(k)) for k in ("N", "A", "k")})
    pairs = []
    for (parent, ordinal), group in groups.items():
        _require(len({r["lang"] for r in group.values()}) == 1, "Conflicting pair languages")
        reasons = []
        if segment and parent not in parents:
            reasons.append("parent_not_in_articles")
        for origin in SIDES:
            r = group.get(origin)
            if not r:
                reasons.append(f"{origin}=unmeasured")
                continue
            if r["status"] != "ok":
                reasons.append(f"{origin}={r['reason'] or r['status']}")
                continue
            for key in ("tts", "perturbation", "shuffle", "chars"):
                if r[key] is None:
                    reasons.append(f"{origin}=missing_{key}")
            if reasons:
                continue
            _require(math.isfinite(r["tts"]) and r["tts"] > 0 and
                     all(0 <= r[k] <= 2 for k in ("perturbation", "shuffle")), "Invalid primary measurement")
            _require(type(r["chars"]) is int and r["chars"] > (2000 if segment else 0),
                     "Invalid document length")
            _require(r["phd"] is None or math.isfinite(r["phd"]) and r["phd"] > 0, "Invalid PHD")
            if all(r[k] is not None for k in ("N", "A", "k")):
                _require(0 <= r["k"] <= r["A"] <= r["N"], "Invalid substitution counts")
        if reasons:
            dropped.append(dict(parent_id=parent, ordinal=ordinal, reasons=reasons))
        else:
            pairs.append(tuple(group[o] for o in SIDES))
    return pairs, dropped


def _scalar_verify(sides, stats, shuffle):
    """Independent arithmetic using scalar counts, ratios and every alignment."""
    def divergence(p, q):
        return max(0., math.fsum(x * math.log(x/y) for x, y in zip(p, q, strict=True)))

    values = [r["tts"] for side in sides for r in side]
    lo, hi = min(values), max(values)
    step = ((hi if hi > lo else lo + 1.) - lo) / 12
    cuts = [lo + j * step for j in range(1, 12)]
    probabilities = []
    for side, expected in zip(sides, stats["counts"], strict=True):
        counts = Counter(bisect_right(cuts, r["tts"]) for r in side)
        _require([counts[j] for j in range(12)] == expected, "Independent bin count mismatch")
        probabilities.append([(counts[j] + .5)/(len(side) + 6) for j in range(12)])
    p, q = probabilities
    forward, reverse = divergence(p, q), divergence(q, p)
    _check(stats["kl_hg"], forward, "KL H→G")
    _check(stats["kl_gh"], reverse, "KL G→H")
    _check(stats["kltts"], abs(forward - reverse), "KL_TTS")
    a, b = [math.fsum(r["perturbation"] for r in side) for side in sides]
    _check(stats["delta"], math.log(a/b) if a and b else None, "Δ_shift")

    # Every language already has paired H/G data. The selection step is the identity.
    if any(not any(r["shuffle"] for r in side) for side in sides):
        _check(stats["klshuffle"], None, "zero shuffle mass")
        return

    def ordered(side, draw):
        def order(r):
            payload = [draw, 42, r["lang"], r["source_id"], r["origin"], 0]
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            return r["lang"], sha256(raw).digest(), r["source_id"]
        mass = [r["shuffle"] + 1e-10 for r in sorted(side, key=order)]
        total = math.fsum(mass)
        return [v/total for v in mass]

    _require(len(shuffle["alignments"]) == 128, "Incomplete alignment coverage")
    values = []
    for j in range(128):
        values.append(divergence(*(ordered(side, j) for side in sides)))
        _check(shuffle["alignments"][j]["value"], values[-1], f"alignment {j}")
    _check(stats["klshuffle"], median(values), "KL_shuffle")


def _scope(pairs, scope):
    return [p for p in pairs if scope == "all" or p[0]["lang"] == scope]


def _ratio(values):
    return median(g/h for h, g in zip(*values, strict=True)) if all(values) and min(values[0]) > 0 else None


def _statistics(pairs):
    n = len(pairs)
    stats = dict(n=n, parents=len({h["parent_id"] for h, _ in pairs}),
                 **dict.fromkeys(FIELDS), reason=None)
    if not n:
        stats["reason"] = "no_eligible_pairs"
        return stats
    sides = [list(side) for side in zip(*pairs, strict=True)]
    raw = {}
    for key in ("tts", "perturbation", "shuffle", "phd", "chars", "words", "tokens", "k", "N", "A"):
        name = "syn" if key == "perturbation" else key
        a, b = raw[key] = [[r[key] for r in side if r[key] is not None] for side in sides]
        stats[name] = [fmean(v) if v else None for v in (a, b)]
        stats[name+"_n"] = [len(a), len(b)]
        stats[name+"_median"] = [median(v) if v else None for v in (a, b)]
        if key in ("tts", "perturbation", "shuffle"):
            value = float(wasserstein_distance(a, b))
            direct = math.fsum(abs(x-y) for x, y in zip(sorted(a), sorted(b), strict=True))/n
            _check(value, direct, "W1 "+key)
            stats["w1_"+name] = value
    for target, key in (("ratio", "chars"), ("word_ratio", "words"), ("token_ratio", "tokens")):
        stats[target] = _ratio(raw[key]) if all(len(v) == n for v in raw[key]) else None
    ratios = [g["chars"]/h["chars"] for h, g in pairs]
    stats["within20"] = sum(.8 <= q <= 1.2 for q in ratios)
    stats["below50"] = sum(q < .5 for q in ratios)
    human, machine = raw["chars"]
    machine = sorted(machine)
    stats["length_auc"] = sum(bisect_left(machine, v) + bisect_right(machine, v)
                              for v in human)/(2*n*n)
    for field, denom in (("fraction", "N"), ("eligible_fraction", "A")):
        stats[field] = [sum(k)/sum(d) if len(k) == len(d) == n and sum(d) else None
                        for k, d in zip(raw["k"], raw[denom], strict=True)]
    hist = tts_histogram(*raw["tts"], bins=12, alphas=(.5,))
    stats.update(edges=hist["edges"], counts=[hist["counts_h"], hist["counts_g"]])
    _check(stats["w1_tts"], hist["wasserstein"], "histogram W1")
    if n < 2:
        stats["reason"] = "fewer_than_two_pairs"
        return stats
    profile = hist["profiles"][0]
    delta, reason, limit = delta_shift(*(float(np.mean(z)) for z in raw["perturbation"]))
    shuffle = index_shuffle([r for side in sides for r in side], seed=42, alignments=128, epsilon=1e-10)
    _require(shuffle["n_h"] == shuffle["n_g"] == n, "Shuffle coverage differs from cohort")
    stats.update(kltts=profile["value"], kl_hg=profile["forward"], kl_gh=profile["reverse"],
                 delta=delta, delta_reason=reason, delta_limit=limit,
                 klshuffle=shuffle["value"], klshuffle_reason=shuffle["reason"],
                 klshuffle_interval=[shuffle["low"], shuffle["high"]],
                 alignments=shuffle["alignments"])
    _scalar_verify(sides, stats, shuffle)
    return stats


def _panel(pairs):
    return {scope: _statistics(_scope(pairs, scope)) for scope in SCOPES}


def _comparison(full, parts):
    """Match both views by parent, then resample whole parents inside each language."""
    groups = defaultdict(list)
    for pair in parts:
        groups[pair[0]["parent_id"]].append(pair)
    _require({h["parent_id"] for h, _ in full} == set(groups), "Comparison cohort differs")
    retention = []
    for side in range(2):
        total = sum(p[side]["chars"] for p in full)
        retained = sum(p[side]["chars"] for p in parts)
        retention.append(retained/total if total else None)
    sizes = Counter(map(len, groups.values()))
    out = dict(retention=retention, counts_per_parent={str(k): v for k, v in sorted(sizes.items())},
               intervals={}, draws=0, undefined_draws={})
    if len(full) < 2:
        return out
    strata = []
    for lang in ("ru", "en"):
        rows = []
        for h, g in _scope(full, lang):
            pieces = sorted(groups[h["parent_id"]], key=lambda p: p[0]["ordinal"])
            sums = [math.fsum(p[j]["perturbation"] for p in pieces) for j in (0, 1)]
            whole = [h["perturbation"], g["perturbation"]]
            first = [r["perturbation"] for r in pieces[0]]
            rows.append(whole + sums + [v/len(pieces) for v in sums] + first +
                        [v*len(pieces) for v in whole])
        if rows:
            strata.append(np.asarray(rows, dtype=float))

    def estimate(totals):
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.log(totals[..., ::2] / totals[..., 1::2])
            a, b, equal, first, weighted = values.T
            return dict(whole=a, segment=b, change=b-a, absolute_gain=np.abs(a)-np.abs(b),
                        equal_parent=equal, first=first, weighted_whole=weighted)

    point = estimate(sum(z.sum(axis=0) for z in strata))
    draws = out["draws"] = PROTOCOL["paired_bootstrap"]
    rng = np.random.default_rng(PROTOCOL["seed"])
    totals = np.zeros((draws, 10))
    # Bound RAM for large cohorts without changing draw order.
    for z in strata:
        for i in range(0, draws, 128):
            chunk = totals[i:i+128]
            chunk += z[rng.integers(len(z), size=(len(chunk), len(z)))].sum(axis=1)
    for name, simulated in estimate(totals).items():
        value = float(point[name])
        out["undefined_draws"][name] = missing = int((~np.isfinite(simulated)).sum())
        # Never silently condition a confidence interval on nonzero denominators.
        bounds = [None, None] if missing else np.percentile(simulated, [2.5, 97.5]).tolist()
        out["intervals"][name] = [value if math.isfinite(value) else None, *bounds]
    return out


def _records(pairs):
    return [r for pair in pairs for r in pair]


def aggregate(whole, segments):
    """Build the two report payloads before any rendering or filesystem writes."""
    signatures = {r["measurement_signature"] for rows in (whole, segments)
                  for r in rows if r.get("measurement_signature")}
    _require(len(signatures) <= 1, "Mixing different measurement methods")
    main, missing = _pairs(whole)
    parents = {h["source_id"]: h["lang"] for h, _ in main}
    parts, lost = _pairs(segments, parents)
    shared = {h["parent_id"] for h, _ in parts}
    matched = [p for p in main if p[0]["source_id"] in shared]
    parameters = dict(schema=1, protocol=PROTOCOL, method=next(iter(signatures), None))
    articles = dict(**parameters, unit="whole", stats=_panel(main), observations=_records(main),
                    excluded=missing)
    fragments = dict(**parameters, unit="segment", stats=_panel(parts), observations=_records(parts),
                     excluded=lost, unmatched=[k for k in parents if k not in shared],
                     matched=articles["stats"] if len(matched) == len(main) else _panel(matched),
                     article_observations_sha256=hexdigest(canonical(articles["observations"])),
                     comparison={})
    for lang in SCOPES:
        baseline, stats = fragments["matched"][lang], fragments["stats"][lang]
        _require(baseline["n"] == stats["parents"], "Inconsistent parent counts")
        effects = _comparison(_scope(matched, lang), _scope(parts, lang))
        if effects["intervals"]:
            for key, view in (("whole", baseline), ("segment", stats)):
                _check(view["delta"], effects["intervals"][key][0], "matched "+key)
        fragments["comparison"][lang] = effects
    return articles, fragments


def _number(value, digits=6):
    if value is None:
        return "—"
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def _pct(value):
    return "—" if value is None else _number(100*value, 1)+"%"


def _both(row, name, digits=5):
    return " / ".join(_number(v, digits) for v in row.get(name, [None, None]))


def _table(title, headers, rows, *, paper=False):
    style = "paper" if paper else "scroll"
    head = "".join(f'<th scope="col">{s}</th>' for s in headers)
    rendered = []
    for row in rows:
        _require(len(row) == len(headers), "Column count mismatch")
        rendered.append(f'<tr><th scope="row">{row[0]}</th>' +
                        "".join(f"<td>{x}</td>" for x in row[1:]) + "</tr>")
    return (f'<div class="{style}" tabindex="0" role="region" aria-label="{escape(title)}">'
            f'<table aria-label="{escape(title)}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rendered)}</tbody></table></div>')


def _scores(stats, title):
    headers = ["Срез", "Пар", "KL<sub>TTS</sub> ↓", "Δ<sub>shift</sub> → 0",
               "KL<sub>shuffle</sub> ↓", "W₁ TTS ↓", "W₁ замены ↓", "W₁ перестановки ↓"]
    rows = [[scope.upper(), stats[scope]["n"], *(_number(stats[scope][k]) for k in FIELDS)]
            for scope in SCOPES]
    return _table(title, headers, rows, paper=True)


def _details(stats):
    def language_rows(columns):
        return [[lang.upper(), *columns(stats[lang])] for lang in SCOPES]

    lengths = _table("Медианы длины", ["Срез", "Символов", "М/Ч в символах", "М/Ч в словах",
                     "М/Ч в токенах", "В пределах ±20%", "Короче половины", "AUC длины"],
                     language_rows(lambda s: [_both(s, "chars_median", 1), _pct(s.get("ratio")),
                                               _pct(s.get("word_ratio")), _pct(s.get("token_ratio")),
                                               s.get("within20", "—"), s.get("below50", "—"),
                                               _number(s.get("length_auc"), 3)]))
    means = _table("Средние сдвиги", ["Срез", "Замен в тексте", "От всех слов", "От доступных",
                   "Сдвиг от замен", "Сдвиг от перестановки"],
                   language_rows(lambda s: [_both(s, "k", 1),
                                             *(" / ".join(map(_pct, s.get(key, (None, None))))
                                               for key in ("fraction", "eligible_fraction")),
                                             _both(s, "syn", 6), _both(s, "shuffle", 6)]))
    topology = _table("Средние и две направленные KL",
                      ["Срез", "TTS", "Глобальная PHD", "Измерено PHD", "KL Ч → М", "KL М → Ч"],
                      language_rows(lambda s: [_both(s, "tts", 4), _both(s, "phd", 4),
                                                _both(s, "phd_n", 0), _number(s.get("kl_hg")),
                                                _number(s.get("kl_gh"))]))
    return f"""<section id="details"><h2>Длина и преобразования</h2>
<p>В каждой паре чисел слева указан человек, справа — модель. М/Ч показывает медиану отношений длины
генерации к длине исходника внутри пары.</p>{lengths}
<p class="small">Допуск ±20% и порог 50% относятся к символам. AUC длины показывает вероятность,
что случайный исходник длиннее случайной генерации. Равенства получают половинный вес.</p>
<h3>Сдвиги и доля замен</h3>{means}
<p class="small">Число замен округляется от 70% позиций с допустимым синонимом.
Доли рассчитаны по сумме замен и сумме слов либо доступных позиций.</p>
<h3>Внутренняя размерность</h3>{topology}
<p class="small">TTS усредняет значения по окнам из 100 токенов с шагом 32.
Глобальная PHD использует все токены. Обе направленные KL могут быть близки
даже при различии распределений. Их дополняет расстояние Вассерштейна.</p></section>"""


def _matched(data):
    before, after = data["matched"], data["stats"]
    effects = data["comparison"]

    def band(scope, name):
        x, lo, hi = effects[scope]["intervals"].get(name, (None, None, None))
        if lo is None or hi is None:
            return _number(x, 4)
        return f"{_number(x, 4)} [{_number(lo, 4)}…{_number(hi, 4)}]"

    delta = _table("Изменение сдвига на тех же статьях",
                   ["Срез", "Статьи → сегменты", "Δ до", "Δ после", "Уменьшение |Δ|, 95% ДИ"],
                   [[s.upper(), f'{before[s]["n"]} → {after[s]["n"]}', _number(before[s]["delta"]),
                     _number(after[s]["delta"]), band(s, "absolute_gain")] for s in SCOPES])
    exposure = _table("Состав и вес", ["Срез", "Сохранено символов Ч / М", "Ровно одна пара сегментов",
                      "Δ при равном весе статей", "Δ по первым доступным сегментам"],
                      [[s.upper(), " / ".join(map(_pct, effects[s]["retention"])),
                        effects[s]["counts_per_parent"].get("1", 0), band(s, "equal_parent"),
                        band(s, "first")] for s in SCOPES])
    return f"""<section id="paired"><h2>Эффект нарезки на тех же статьях</h2>
<p>Ниже приведены метрики полных статей, от которых получены измеренные пары сегментов.
Пар статей без пригодных парных сегментов в этом срезе — {len(data['unmatched'])}.</p>
{_scores(before, "Те же статьи целиком")}
<h3>Изменение Δ<sub>shift</sub></h3>{delta}
<p class="small">Положительное уменьшение означает приближение к нулю. Скобки содержат 95%-й интервал.
В 5 000 парных выборках бутстрэпа (seed 42) статьи извлекаются внутри каждого языка
вместе со всеми своими сегментами. При неопределённой оценке интервал отсутствует.</p>
<h3>Влияние отбора фрагментов и веса статей</h3>{exposure}
<p class="small">При равном весе статей сдвиги сначала усредняются внутри каждой статьи.
Сохранённая доля рассчитана по сумме длин тех же статей. При нарезке меняются длина,
содержание и вес статей, поэтому эффект одной только длины не установлен.</p></section>"""


EXTRA_STYLE = """header{padding:1.75rem 0 1.4rem}header h1{font-size:clamp(1.95rem,3.8vw,2.85rem)}
header p{font-variant-numeric:tabular-nums}nav .wrap{gap:.4rem 1.55rem}
section{margin-top:1.6rem}section>p{max-width:none}h2{font-size:clamp(1.5rem,3vw,2.05rem)}
.paper{overflow:auto;background:white;margin:.8rem 0 .4rem}
.paper table{font:1.19rem/1.26 'Times New Roman',serif;color:#151c21;font-variant-numeric:tabular-nums;border-block:1.8px solid #142b32;white-space:nowrap}
.paper th,.paper td,.paper tr:nth-child(even) td{padding:.49rem .95rem;text-align:center;border:0;background:white;font-size:inherit;color:inherit}
.paper th:first-child{text-align:left}.paper th[scope=row]{font-weight:400}.paper thead{border-bottom:1px solid #16262c}
.paper sub{font-size:72%;vertical-align:-.22em}.paper .current>*{font-weight:bold!important}
.paper tbody tr:hover>*{background:#f0f6f4}.small{margin:.44rem 0}
details>h3{margin-top:1.05rem}.figure-title{display:flex;align-items:baseline;gap:1rem;justify-content:space-between}
.save{font-size:.92em;white-space:nowrap}.plot{display:block;cursor:zoom-in}
.plot img{margin-block:1rem .75rem}.card{scroll-margin:0}
dialog{max-width:98vw;width:fit-content;max-height:98vh;border:none;border-radius:6px;padding:.65rem;overflow:auto}
dialog::backdrop{background:rgba(12,28,34,.80)}dialog button{border:1px solid #cbd6d8;border-radius:5px;background:white;padding:.35rem .7rem;cursor:pointer;font:inherit;color:var(--teal)}
div.control{display:flex;justify-content:space-between;align-items:center;margin-bottom:.6rem;position:sticky;left:0;top:0;background:white;gap:.8rem}
dialog img{width:min(92vw,1850px);max-height:83vh;object-fit:contain;display:block;cursor:zoom-in}
dialog img.large{width:1800px;max-height:none;cursor:zoom-out}
@media(max-width:720px){header{padding:1.15rem 0}nav .wrap{font-size:.9rem;gap:.4rem .8rem}.paper table{font-size:1rem}.paper th,.paper td,.paper tr:nth-child(even) td{padding:.48rem .59rem}.paper th:first-child{position:sticky;left:0;border-right:1px solid #e6eeed}.figure-title h3{font-size:1rem}.small,figcaption{font-size:.88rem}}
@media print{.paper{overflow:visible}.paper table{font-size:11pt}.paper th,.paper td,.paper tr:nth-child(even) td{padding:.35rem .3rem}.paper,figure,h2,h3{break-inside:avoid}h2,h3,.figure-title{break-after:avoid}.save,dialog,summary,details:not([open]){display:none}header{padding:0}.grid{display:block}.grid .card{margin:.7rem 0}.card{border:none;padding:.2rem 0}.plot img{margin:.4rem 0}figcaption{font-size:9pt}}

.paper td,.paper th,.paper tr:nth-child(even) td{padding-inline:.65rem}
@media print{.paper table{font-size:10pt}.paper td,.paper th,.paper tr:nth-child(even) td{padding-inline:.22rem}}
.other{margin-left:auto;color:#884514}.paper{overflow-x:auto}.scroll td:first-child{white-space:normal;text-align:left}.scroll+h3{margin-top:1.75rem}section>h3{margin-top:1.5rem}.scroll th{white-space:nowrap}@media print{.other{display:none}.scroll{overflow:visible}.scroll th{white-space:normal}.scroll table{font-size:9pt}.scroll th,.scroll td{padding:.25rem}}
.scroll th{white-space:normal;max-width:22rem}.scroll td{padding-inline:.56rem}
.note{padding:.72rem 1rem;border-left:4px solid var(--teal);background:var(--tint);color:var(--ink)}
"""

VIEWER = """<dialog aria-labelledby="picture-title"><div class="control"><strong id="picture-title"></strong><button type="button" autofocus>Закрыть</button></div><img alt=""></dialog>
<script>
const dlg=document.querySelector('dialog'), preview=dlg.querySelector('img');
for(const fig of document.querySelectorAll('figure')){
 const src=fig.querySelector('img'), save=fig.querySelector('.save'), link=fig.querySelector('.plot');
 save.href=src.src;link.href=src.src;
 link.addEventListener('click',event=>{
  if(!dlg.showModal||event.ctrlKey||event.metaKey||event.shiftKey)return;
  event.preventDefault();preview.src=src.src;preview.alt=src.alt;
  dlg.querySelector('strong').textContent=src.alt;preview.classList.remove('large');
  dlg.showModal();dlg.scrollTo(0,0);
 });
}
preview.addEventListener('click',()=>preview.classList.toggle('large'));
dlg.querySelector('button').addEventListener('click',()=>dlg.close());
dlg.addEventListener('click',event=>{if(event.target===dlg)dlg.close()});
</script></body></html>"""


def _figures(data, output):
    kind = data["unit"]
    captions = charts.captions(kind)
    cards = []
    for key, svg in charts.figures(data["observations"], data["stats"], kind).items():
        title, caption = captions[key]
        name = f"{kind}-{key}.svg"
        write_bytes(output/name, svg.encode())
        src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode("ascii")
        cards.append(f"""<figure class="card" id="{key}"><div class="figure-title"><h3>{title}</h3>
<a class="save" download="{name}" href="{name}" aria-label="Скачать SVG «{title}»">SVG ↓</a></div>
<a class="plot" href="{name}" aria-label="Открыть в полном размере «{title}»"><img alt="{title}" src="{src}"></a>
<figcaption>{caption}</figcaption></figure>""")
    return '<section><h2>Графики</h2><div class="grid" style="margin-top:.85rem">' + "".join(cards) + "</div></section>"


def _render(output, stem, data, quality_section):
    stats = data["stats"]
    total = stats["all"]
    segment = data["unit"] == "segment"
    extra = ""
    if segment:
        title = "02 · Парные сегменты"
        intro = ("Режем до первой границы предложения строго после 2 000 символов. "
                 "В каждой паре статей оставляем одинаковое число начальных сегментов по меньшей стороне. "
                 "Совпадение порядковых номеров не гарантирует совпадения содержания.")
        other = '<a class="other" href="articles.html">← Полные статьи</a>'
        more = '<a href="#paired">До и после</a>'
        extra = _matched(data)
    else:
        title = "01 · Полные статьи"
        intro = ("В расчёт входят все принятые пары текущей выборки до балансировки внутри партий. "
                 "Пригодность статьи не зависит от того, удалось ли получить парные сегменты.")
        other = '<a class="other" href="segments.html">Парные сегменты →</a>'
        more = '<a href="#quality">Приёмка</a>' if quality_section else ""
    if total["n"]:
        note = (f'Медианное отношение длины генерации к длине исходника в символах — {_pct(total["ratio"])}. '
                f'В пределах ±20% по длине находятся {total["within20"]} из {total["n"]} пар.')
    else:
        note = "Для этого отчёта пока нет полных пар с пригодными измерениями."
    if data["excluded"]:
        note += f' Исключено неполных или непригодных пар при сборке отчёта — {len(data["excluded"])}.'
    if data["synthetic"]:
        note = "Проверка конвейера на синтетических данных. " + note
    if data["synthetic"] or not total["n"]:
        title += " · " + ("Проверка" if data["synthetic"] else "Нет данных")
    figures = _figures(data, output)
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SciDat · {title}</title><style>{STYLE}{EXTRA_STYLE}</style></head>
<body><header><div class="wrap"><h1>{title}</h1>
<p>SciDat · {charts.ru_pairs(total['n'])} · RU — {stats['ru']['n']} · EN — {stats['en']['n']}</p></div></header>
<nav aria-label="Разделы отчёта"><div class="wrap"><a href="#metrics">Метрики</a>
<a href="#tts">TTS</a><a href="#phd">PHD</a><a href="#shifts">Сдвиги</a>
<a href="#length">Длина</a>{more}<a href="#details">Средние</a>{other}</div></nav>
<main><section id="metrics"><h2>Метрики</h2>{_scores(stats, title)}
<p class="note">{note}</p><p>{intro}</p>
<p class="small">ALL рассчитан на объединении двух языков. Для Δ важна близость к нулю.
Отрицательный знак означает больший средний сдвиг у модели после замены синонимами.
Расстояния Вассерштейна W₁ сравнимы в пределах одного признака.</p></section>
{figures}{extra}{_details(stats)}{quality_section}
<section><h2>Как читать результаты</h2>
<p>Δ<sub>shift</sub> — натуральный логарифм отношения средних сдвигов человека и модели.
KL<sub>TTS</sub> — модуль разности двух направленных KL на 12 общих интервалах с добавлением
0,5 ко всем частотам до нормировки. Для KL<sub>shuffle</sub> берётся медиана по 128 независимым
сопоставлениям классов внутри языков. W₁ измеряет расхождение эмпирических распределений
без разбиения на интервалы.</p>
<p class="small">Три основные метрики требуют минимум двух пар. При нулевом среднем сдвиге
хотя бы одного класса соответствующую Δ или KL перестановки не показываем.
Прочерк обозначает отсутствие данных или неопределённое значение.
Все рассчитанные основные показатели и W₁ сверены двумя реализациями.</p>
<details><summary>Происхождение данных</summary>
<p>Методика <code>{escape(data['method'] or '—')}</code><br>
SHA-256 наблюдений <code>{data['observations_sha256']}</code><br>
<a href="{stem}.json">Наблюдения и расчёты в JSON</a></p></details>
<p>{other}</p></section></main>{VIEWER}"""


def publish(output: Path, whole: list[dict], segments: list[dict], quality_rows: list[dict]) -> None:
    """Write article and segment HTML, machine-readable observations and standalone SVGs."""
    output = Path(output)
    articles, parts = aggregate(whole, segments)
    selected = {r["parent_id"] for r in articles["observations"]}
    quality_section = ""
    flags = {r.get("synthetic", False) for r in quality_rows}
    _require(len(flags) <= 1, "Mixing synthetic and live generation")
    if quality_rows:
        from .quality import html
        quality_section = html(quality_rows, selected)
        articles["quality_sha256"] = hexdigest(canonical(quality_rows))
    for stem, data in (("articles", articles), ("segments", parts)):
        data["synthetic"] = True in flags
        data["observations_sha256"] = hexdigest(canonical(data["observations"]))
        page = _render(output, stem, data, quality_section if stem == "articles" else "")
        save(output/(stem+".json"), data)
        write_bytes(output/(stem+".html"), page.encode())
