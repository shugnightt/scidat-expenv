"""Reproduce the two-stage decisions and describe the answers without editing them.

audit() reads a finished result directory. Each JSON-compatible row describes
one assignment, including failed attempts. It contains no prompts, document
excerpts or response bodies. html() does not select pairs or change the cohort.
"""
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
import re
from statistics import median
import unicodedata

from generation.protocol import ANSWER_LIMIT, STAGES, request, source_inventory
from generation.records import digest, read_record
from generation.replay_quality import _delivery
from generation.study_screening import admission, summary_length_screening
from generation.user19_quality import (
    REPEATED_WORDS, SOURCE_WORDS, _ISSUE, _LABEL, _LAYOUT, _SPAN, words,
)
from pipeline.io import hexdigest, read, safe_parts


LEVELS = (4, 5, 8, 10, 12, 15, 20, 25, 30, 40, 50)
STAGE = {"summary": "Конспект", "article": "Статья"}
SCOPES = ("ru", "en", "all")


def _check(condition, message):
    if not condition:
        raise ValueError(f"Generation audit: {message}")


class _Index:
    """Word suffix automaton. No hashing approximation or quadratic alignment.

    States group substrings with identical end positions. Suffix links point
    to successively shorter suffixes. Clones split a state when the new prefix
    gives the shorter substring an additional occurrence.
    """
    def __init__(self, tokens):
        length, links, edges = [0], [-1], [{}]
        self.ends = []
        last = 0
        for token in tokens:
            p, last = last, len(edges)
            self.ends.append(last)
            edges.append({})
            length.append(length[p] + 1)
            links.append(0)
            while p >= 0 and token not in edges[p]:
                edges[p][token] = last
                p = links[p]
            if p < 0:
                continue
            q = edges[p][token]
            if length[p] + 1 == length[q]:
                links[last] = q
                continue
            clone = len(edges)
            edges.append(edges[q].copy())
            length.append(length[p] + 1)
            links.append(links[q])
            links[q] = links[last] = clone
            while p >= 0 and edges[p].get(token) == q:
                edges[p][token] = clone
                p = links[p]
        self.length, self.links, self.edges = length, links, edges

    def match(self, other):
        """Length of the longest matching suffix at each word of other."""
        state = size = 0
        out = []
        for token in other:
            while state and token not in self.edges[state]:
                state = self.links[state]
                size = self.length[state]
            state = self.edges[state].get(token, 0)
            size = size + 1 if state else 0
            out.append(size)
        return out

    def repetitions(self):
        """Return longest repeated run, and longest with disjoint occurrences."""
        lo = [len(self.ends)] * len(self.length)
        hi = [-1] * len(self.length)
        for i, state in enumerate(self.ends):
            lo[state] = hi[state] = i
        any_repeat = disjoint = 0
        for state in sorted(range(1, len(lo)), key=self.length.__getitem__, reverse=True):
            # Every end position of a phrase is also one of each suffix.
            parent = self.links[state]
            lo[parent] = min(lo[parent], lo[state])
            hi[parent] = max(hi[parent], hi[state])
            gap = hi[state] - lo[state]
            if gap > 0:
                any_repeat = max(any_repeat, self.length[state])
                disjoint = max(disjoint, min(gap, self.length[state]))
        return any_repeat, disjoint


def _coverage(lengths):
    """Count the union of word positions in qualifying windows in the target."""
    out = {}
    longest = max(lengths, default=0)
    for level in LEVELS:
        covered = last_end = 0
        if level <= longest:
            for end, length in enumerate(lengths, 1):
                if length >= level:
                    covered += min(level, end - last_end)
                    last_end = end
        out[str(level)] = covered
    return out


def _matches(h, content, profile, g):
    common = _Index(h).match(g)
    # Intersect matches *ending at the same position in G*. Overlap of two
    # unrelated covered intervals does not prove a shared phrase in H, S and G.
    def path(note):
        return [min(x, y) for x, y in zip(common, _Index(note).match(g), strict=True)]

    c, p = path(content), path(profile)
    repeat, separate = _Index(g).repetitions()
    return {
        "words": len(g), "longest": max(common, default=0), "coverage": _coverage(common),
        "content": max(c, default=0), "profile": max(p, default=0),
        "content_coverage": _coverage(c), "profile_coverage": _coverage(p),
        "repeat": repeat, "repeat_disjoint": separate,
    }


def _boundaries(result):
    """Use only the boundary checkpoints already produced for sentence shuffle."""
    cache, methods = {}, set()
    for path in (result / "sentence-boundaries").glob("*.json"):
        row = read(path)
        checksum = row.pop("payload_sha256")
        key, method = row["text_sha256"], row["method_sha256"]
        _check(digest(row) == checksum and digest([method, key]) + ".json" == path.name,
               "sentence checkpoint mismatch")
        methods.add(method)
        _check(len(methods) == 1 and key not in cache, "ambiguous sentence boundaries")
        cache[key] = row["spans"]
    return cache


def _sentences(text, boundaries):
    spans = boundaries.get(hexdigest(text.encode()))
    if spans is None:
        return None
    result, end = [], 0
    for a, b in spans:
        _check(type(a) is int and type(b) is int and end <= a < b <= len(text)
               and not text[end:a].strip() and not text[a].isspace() and not text[b-1].isspace(),
               "invalid sentence boundary")
        end = b
        result.append(tuple(words(unicodedata.normalize("NFKC", text[a:b]))))
    _check(result and not text[end:].strip(), "incomplete sentence coverage")
    return result


def _whole(units, target):
    """Count each complete input sentence once, even when it occurs many times."""
    if units is None:
        return None
    index = defaultdict(list)
    for j, t in enumerate(target):
        index[t].append(j)
    hits = []
    for order, unit in enumerate(units):
        if not unit:
            continue
        for j in index.get(unit[0], ()):
            if target[j:j+len(unit)] == unit:
                hits.append([order, j, len(unit)])
                break
    return dict(units=len(units), complete=sum(n >= 4 for _, _, n in hits),
                short=sum(n < 4 for _, _, n in hits), hits=hits)


def _prefix_cost(a, b):
    """Word Levenshtein distance to the best prefix of b (shorter on ties)."""
    row = list(range(len(b)+1))
    for i, t in enumerate(a, 1):
        prev, row = row, [i]
        for j, u in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j-1] + (t != u)))
    return min((d, n) for n, d in enumerate(row))


def _near(h, g):
    """First 12-word source window within two word insertions, deletions or changes.

    At least ten matches in at most three runs leave a four-word exact anchor.
    Align only its two flanks, allowing free external endpoints in G. The search
    includes the last window and may cross sentence boundaries.
    """
    if len(h) < 12 or len(g) < 10:
        return None
    anchors = defaultdict(list)
    for i in range(len(h)-3):
        anchors[h[i:i+4]].append(i)
    for j in range(len(g)-3):
        for i in anchors.get(g[j:j+4], ()):
            for start in range(max(0, i-8), min(i, len(h)-12)+1):
                left = i-start
                a, n = _prefix_cost(h[start:i][::-1], g[max(j-left-2, 0):j][::-1])
                if a <= 2:
                    right = 8-left
                    b, m = _prefix_cost(h[i+4:start+12], g[j+4:j+4+right+2])
                    if a+b <= 2:
                        return dict(h=start, g=j-n, h_words=12, g_words=n+4+m, edits=a+b)
    return None


def _passages(h, g, ht, gt, longest, boundaries):
    """Supplementary NFKC diagnostics only. A missing side has no zero count."""
    ht, gt = tuple(ht), tuple(gt)
    h_units = _whole(_sentences(h, boundaries), gt)
    g_units = _whole(_sentences(g, boundaries), ht)
    direct = longest >= 8 or any(u and u["complete"] for u in (h_units, g_units))
    checked = not direct and len(ht) >= 12 and len(gt) >= 10
    witness = _near(ht, gt) if checked and longest >= 4 else None
    return dict(source_units=h_units, target_units=g_units, exact8=longest >= 8,
                both_available=h_units is not None and g_units is not None,
                near_checked=checked, near_only=witness)


def _compare(h, content, profile, g, boundaries=None):
    texts = (h, content, profile, g)
    tokens = [words(t) for t in texts]
    original = _matches(*tokens)
    legacy = [words(unicodedata.normalize("NFKC", t)) for t in texts]
    # Omit an identical payload. An explicit flag distinguishes reuse from
    # a missing observation. Only casefold is applied by the admission policy.
    result = {"casefold": original, "nfkc_tokens_equal": tokens == legacy}
    if tokens != legacy:
        result["nfkc_casefold"] = _matches(*legacy)
    longest = result.get("nfkc_casefold", original)["longest"]
    result["passages"] = _passages(h, g, legacy[0], legacy[3], longest, boundaries or {})
    return result


_SIGNALS = {
    "references": r"\b(?:references|bibliography|источники и литература|список (?:литературы|источников)|библиографический список)\b",
    "abstract": r"\b(?:abstract|keywords|key words|ключевые слова|аннотация)\b",
    "metadata": r"\b(?:doi\s*[:.]?\s*10\.|orcid|(?:e-?)?mail:|УДК\b|UDC\b|received[: ]+\d|принята к печати|конфликт интересов|conflicts? of interest)\b|©|[\w.%+-]+@[\w.-]+\.[a-z]{2,}",
    "slot": r"\[(?:author|insert|name|date|year|missing|add|укажите|вставьте|фио|автор)\b|placeholder|lorem ipsum|XXXX|<[^<>]{0,20}(?:NAME|AUTHOR|YEAR)>",
    "tags": r"</?(?:content|source|profile|think(?:ing)?|analysis|reasoning|assistant|final)>|<\|(?:endoftext|assistant|im_start|im_end)\|>",
    "sections": r"\b(?:introduction|materials and methods|discussion|conclusions?|введение|обсуждение|заключение|выводы)\b",
}
_COUNTS = {
    "digits": r"\d", "punctuation": r"[^\w\s]", "brackets": r"[\[(]", "quotes": r'["«”]',
    "em_dash": "—", "en_dash": "–", "hyphen": "-", "colon": ":", "semicolon": ";",
    "period": r"\.", "list": r"(?:^| )\d{1,2}\. ",
}


def _surface(text):
    raw = words(text)

    def extra(k):
        return max(0, len(raw) - k + 1 - len({tuple(raw[i:i+k]) for i in range(len(raw)-k+1)}))

    delivery = _delivery(text, text)
    return {
        "chars": len(text), "words": len(raw), "repeat8": extra(8), "repeat25": extra(25),
        "latin": len(re.findall("[A-Za-z]", text)), "cyrillic": len(re.findall("[А-Яа-яЁё]", text)),
        "service": bool(_ISSUE.search(text) or _LABEL.match(text) or delivery == "chat_wrapper"),
        "markup": bool(_LAYOUT.search(text) or _SPAN.search(text) or (delivery or "").startswith("markdown")),
        **{key: bool(re.search(pattern, text, re.I)) for key, pattern in _SIGNALS.items()},
        **{key: len(re.findall(pattern, text)) for key, pattern in _COUNTS.items()},
    }


def _detail(reason, text):
    """Preserve the original first reason and add a single diagnostic subtype."""
    if reason == "summary_blocks_invalid":
        tags = re.findall(r"</?(?:content|profile)>", text)
        if not tags:
            return "no_tags"
        if tags != ["<content>", "</content>", "<profile>", "</profile>"]:
            return "tag_structure"
        if re.search(r"<content>\s*</content>|<profile>\s*</profile>", text):
            return "empty_tag"
        return "additional_text"
    if reason == "layout_or_empty":
        if not text:
            return "empty"
        match = _LAYOUT.search(text) or _SPAN.search(text)
        if not match:
            return _delivery(text, text) or "other_layout"
        mark = match.group().strip()
        for prefix, label in (("**", "double_star"), ("*", "star_span"), (chr(96), "backtick"),
                              ("#", "hash"), ("[", "link"), ("|", "pipe"),
                              ("---", "rule"), ("___", "rule"), ("__", "underline")):
            if mark.startswith(prefix):
                return label
        return "other_layout"
    if reason == "service":
        return "label" if _LABEL.match(text) else "service_phrase"
    return reason


def _response(stage, response, source, summary, reason, boundaries):
    text = response["normalized"]
    info = {"chars": len(text), "raw_lines": len(response["raw"].strip().splitlines()),
            "finish": response["meta"]["finish_reason"], "detail": _detail(reason, text)}
    if stage == "summary":
        info["screen"] = summary_length_screening(source["text"], text)
        if info["screen"]["blocks_status"] == "ok":
            content = text.split("</content>", 1)[0][len("<content>"):]
            info.update(content_latin=len(re.findall("[A-Za-z]", content)),
                        content_cyrillic=len(re.findall("[А-Яа-яЁё]", content)))
    elif text and info["finish"] == "stop" and response["meta"]["status"] == "complete":
        content, profile = re.fullmatch(r"<content>(.*?)</content>\s*<profile>(.*?)</profile>", summary).groups()
        info["surface"] = _surface(text)
        if info["surface"]["words"]:
            info.update(_compare(source["text"], content, profile, text, boundaries))
            direct = info["casefold"]
            hit = direct["longest"] >= SOURCE_WORDS
            duplicate = direct["words"] >= REPEATED_WORDS * 2 and direct["repeat"] >= REPEATED_WORDS
            if reason == f"source_{SOURCE_WORDS}":
                _check(hit and not duplicate, "source match disagrees with filter")
                via = [key for key in ("content", "profile") if direct[key] >= SOURCE_WORDS]
                info["detail"] = "+".join(via) if via else "neither"
            if reason == "repeated_passage":
                _check(duplicate, "repetition disagrees with filter")
            if reason is None:
                _check(not (duplicate or hit), "admitted article failed independent overlap check")
    return info


def _stage(folder, stage, source, summary, frozen, signature, boundaries):
    """Verify wire identity, order, first acceptable reply and exhaustion."""
    sid = source["source_id"]
    payload = request(frozen["config"], frozen["pair"][stage], stage, source, summary)
    key = digest(dict(snapshot_sha256=signature, source_id=sid, stage=stage, request_sha256=digest(payload)))
    record = read_record(folder / "request.json")
    _check(record == dict(source_id=sid, stage=stage, stage_sha256=key, payload=payload), "request drift")
    events = []
    answer, accepted = 0, None
    for i, path in enumerate(sorted(folder.glob("attempt-*.json")), 1):
        j = read_record(path)
        _check(j["stage_sha256"] == key and path.name == f"attempt-{i:06d}.json" and
               j["attempt"] == i and accepted is None and answer < ANSWER_LIMIT, "attempt order")
        state = j["state"]
        event = dict(stage=stage, i=i, state=state, seconds=j.get("duration_seconds"))
        if state == "failed":
            _check("response" not in j and "reason" not in j, "answer on failed connection")
            event.update(reason="transport", detail=j["error"]["kind"], http=j["error"].get("http_status"))
        else:
            _check(state in ("rejected", "succeeded"), "unfinished or unknown transport state")
            answer += 1
            response = j["response"]
            reason = admission(stage, response, source, summary_length_screening)
            _check(reason == j.get("reason") and (state == "succeeded") == (reason is None),
                   "admission mismatch")
            event.update(answer=answer, reason=reason,
                         **_response(stage, response, source, summary, reason, boundaries))
            if reason is None:
                accepted = response["normalized"]
        events.append(event)
    _check(accepted is not None or answer == ANSWER_LIMIT, "incomplete stage")
    return events, accepted


def audit(result: Path) -> list[dict]:
    """Read one sealed generation cohort before any language balancing."""
    result = Path(result)
    frozen = read_record(result / "generation/snapshot.json")
    signature = digest(frozen)
    _check(frozen["config"]["max_answers_per_stage"] == ANSWER_LIMIT, "answer budget drift")
    assignments = read(result / "cohort.json")
    boundaries = _boundaries(result)
    sources, rows = [], []
    for item in assignments:
        sid = item["source_id"]
        h = result.joinpath(*safe_parts(item["source_path"])).read_bytes().decode("utf-8")
        _check(hexdigest(h.encode()) == item["source_sha256"] and len(h) == item["source_chars"], "source drift")
        source = dict(source_id=sid, lang=item["lang"], text=h)
        sources.append(source)
        folder = result / "generation/documents" / hexdigest(sid.encode())
        events, summary = _stage(folder / "summary", "summary", source, None, frozen, signature, boundaries)
        article = None
        if summary is None:
            _check(not (folder / "article").exists(), "unexpected article after failed summary")
        else:
            replies, article = _stage(folder / "article", "article", source, summary, frozen, signature, boundaries)
            events.extend(replies)
        last = events[-1]
        if article is None:
            loss = f"delivery_exhausted_{last['stage']}_{ANSWER_LIMIT}_{last['reason']}"
            _check(item["status"] == "excluded" and item["reason"] == loss and
                   not item["article_path"] and not item["article_sha256"], "loss mismatch")
        else:
            _check(item["status"] == "ok" and item["reason"] is None and
                   hexdigest(article.encode()) == item["article_sha256"] and
                   result.joinpath(*safe_parts(item["article_path"])).read_bytes() == article.encode(),
                   "accepted article mismatch")
        _check(len(summary or "") == item["summary_chars"] and len(article or "") == item["generated_chars"],
               "length mismatch")
        rows.append(dict(source_id=sid, lang=item["lang"], status=item["status"], reason=item["reason"],
                         source_sha256=item["source_sha256"], article_sha256=item["article_sha256"],
                         human=_surface(h), attempts=events, synthetic=frozen["synthetic"]))
    _check(source_inventory(sources) == frozen["sources"], "assignment mismatch")
    return rows


_REASONS = {
    "transport": "Сбой запроса", "summary_blocks_invalid": "Структура блоков",
    "summary_content_exceeds_50_percent_of_source": "Content длиннее половины оригинала",
    "wrong_summary_language": "Язык Content", "wrong_language": "Язык статьи",
    "leaked_tags": "Метки в статье", "layout_or_empty": "Оформление или пустой ответ",
    "service": "Служебный текст", "article_chat_wrapper": "Диалоговая оболочка",
    "article_empty": "Пустая статья", "article_markdown_heading": "Заголовок Markdown",
    "article_markdown_fence": "Ограждение кода", "article_markdown_rule": "Разделитель Markdown",
    "article_markdown_table": "Таблица Markdown", "article_markdown_bold": "Полужирный Markdown",
    "repeated_passage": f"Повтор от {REPEATED_WORDS} слов",
    f"source_{SOURCE_WORDS}": f"Совпадение от {SOURCE_WORDS} слов",
}
for _stage_name in STAGES:
    _REASONS.update({_stage_name + "_length_limit_partial": "Лимит токенов, часть ответа",
                     _stage_name + "_length_limit_no_text": "Лимит токенов, ответ пуст",
                     _stage_name + "_not_complete": "Ответ не завершён"})

_DETAILS = {
    "no_tags": "Нет нужных тегов", "tag_structure": "Неверные теги или порядок",
    "empty_tag": "Пустой блок", "additional_text": "Посторонний текст", "empty": "Пусто",
    "double_star": "Двойная звёздочка", "star_span": "Парные звёздочки",
    "backtick": "Обратная кавычка", "hash": "Решётка", "link": "Ссылка Markdown",
    "pipe": "Вертикальная черта", "rule": "Разделитель", "underline": "Подчёркивание",
    "other_layout": "Иная разметка", "service_phrase": "Служебная фраза", "label": "Подпись",
    "content": "Только Content", "profile": "Только Profile", "content+profile": "Оба блока",
    "neither": "Ни один блок",
}


def _table(headers, rows):
    head = "".join(f'<th scope="col">{escape(str(h))}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows)
    return ('<div class="scroll" tabindex="0"><table><thead><tr>' + head +
            '</tr></thead><tbody>' + body + '</tbody></table></div>')


def _slice(rows, scope):
    return [r for r in rows if scope == "all" or r["lang"] == scope]


def _pct(number):
    return f"{100 * number:.2f} %".replace(".", ",")


def _fmt(number):
    return f"{number:.2f}".replace(".", ",")


def _notes(rows):
    results = []
    for scope in SCOPES:
        group = _slice(rows, scope)
        for state, label in (("succeeded", "Принято"), ("rejected", "Отклонено")):
            notes = [a["screen"] for r in group for a in r["attempts"]
                     if a["stage"] == "summary" and a["state"] == state]
            measured = [n for n in notes if n["blocks_status"] == "ok"]
            ratios = [n["content_source_fraction"] for n in measured]
            results.append((scope.upper(), label, len(notes), len(measured),
                            median(n["content_chars"] for n in measured) if measured else "—",
                            median(n["profile_chars"] for n in measured) if measured else "—",
                            _pct(median(ratios)) if ratios else "—", _pct(max(ratios)) if ratios else "—"))
    return "".join([
        "<details><summary>Длина блоков конспекта</summary>",
        _table(["Срез", "Исход", "Ответов", "Разобрано", "Content", "Profile",
                "Content / оригинал", "Максимум"], results),
        '<p class="small">Только для ответов с двумя корректно выделенными непустыми блоками. '
        'Указаны медианы длин в знаках после свёртки пробелов, медиана и максимум доли Content '
        'от длины исходника. Порог 50 % относится только к Content. '
        'В последующие запросы передаются оба принятых блока.</p></details>',
    ])


def _outcomes(rows):
    totals, stages, reasons, counts = [], [], {}, []
    for scope in SCOPES:
        group = _slice(rows, scope)
        total = sum(r["status"] == "ok" for r in group)
        immediate = sum(len(r["attempts"]) == 2 and r["status"] == "ok" for r in group)
        totals.append((scope.upper(), len(group), total, immediate, total - immediate, len(group) - total,
                       _pct(total / len(group)) if group else "—"))
        for stage, name in STAGE.items():
            groups = [[a for a in r["attempts"] if a["stage"] == stage] for r in group]
            groups = [g for g in groups if g]
            states = Counter(a["state"] for g in groups for a in g)
            first = sum(g[0]["state"] == "succeeded" for g in groups)
            stages.append((scope.upper(), name, len(groups), sum(states.values()), states["failed"],
                           first, states["succeeded"] - first, states["rejected"], len(groups) - states["succeeded"]))
            attempts = Counter(sum(a["state"] != "failed" for a in g) for g in groups)
            counts.append((scope.upper(), name, *(attempts[i] for i in range(1, ANSWER_LIMIT + 1))))
    for r in rows:
        for a in r["attempts"]:
            if a["state"] == "succeeded":
                continue
            k = a["stage"], a["reason"], a["detail"]
            n, docs, lost = reasons.setdefault(k, (Counter(), set(), Counter()))
            n[r["lang"]] += 1
            docs.add(r["source_id"])
            if a is r["attempts"][-1] and r["status"] == "excluded":
                lost[r["lang"]] += 1
    details = []
    for (stage, label, detail), (n, docs, lost) in sorted(reasons.items()):
        details.append((STAGE[stage], _REASONS.get(label, label),
                        _DETAILS.get(detail, detail) if label != detail else "—",
                        n["ru"], n["en"], sum(n.values()), len(docs), lost["ru"], lost["en"], sum(lost.values())))
    parts = [
        _table(["Срез", "Назначено", "Пригодно", "Сразу", "После повтора", "Потеряно", "Выход"], totals),
        "<h3>Этапы генерации</h3>",
        _table(["Срез", "Этап", "Назначения", "Запросы", "Сбои", "Принято сразу",
                "После повтора", "Отклонено ответов", "Потеряно пар"], stages),
        f'<p class="small">Первый пригодный ответ завершает этап. Лимит составляет {ANSWER_LIMIT} полученных '
        'ответов на этап. Транспортные сбои входят в число запросов и не расходуют этот лимит. '
        'После окончательного отказа на первом этапе статью не запрашивали.</p>',
        "<details><summary>Число назначений по количеству ответов на этапе</summary>",
        _table(["Срез", "Этап", *range(1, ANSWER_LIMIT + 1)], counts), "</details>",
        _notes(rows),
        "<h3>Причины отклонений и сбоев</h3>",
    ]
    if details:
        parts += [
            _table(["Этап", "Причина", "Уточнение", "RU", "EN", "ALL", "Разных исходников",
                    "Потери RU", "Потери EN", "Потери ALL"], details),
            '<p class="small">Для каждого запроса учтена первая сработавшая причина. Один исходник может '
            'встретиться в нескольких строках. Потеря относится к последнему ответу, исчерпавшему лимит '
            'данного назначения. Для совпадений указано, где ещё найдена общая с оригиналом и статьёй '
            'цепочка пороговой длины. У двух блоков цепочки могут различаться.</p>',
        ]
    else:
        parts.append("<p>В этой серии отклонений и сбоев нет.</p>")
    return "".join(parts)


def _measurements(entries, legacy):
    for a in entries:
        if "casefold" not in a:
            continue
        yield a["nfkc_casefold"] if legacy and not a["nfkc_tokens_equal"] else a["casefold"]


def _passage_table(group):
    rows = []
    for scope in SCOPES:
        measured = [a["passages"] for lang, a in group if (scope == "all" or lang == scope)
                    and "passages" in a]
        def hits(key, size):
            units = [m[key] for m in measured if m[key] is not None]
            return f'{sum(u[size] > 0 for u in units)} / {len(units)}' if units else "—"

        def near(complete):
            tests = [m for m in measured if m["near_checked"] and m["both_available"] == complete]
            return f'{sum(bool(m["near_only"]) for m in tests)} / {len(tests)}' if tests else "—"

        rows.append((scope.upper(), len(measured), sum(m["exact8"] for m in measured),
                     hits("source_units", "complete"), hits("target_units", "complete"),
                     hits("source_units", "short"), hits("target_units", "short"),
                     near(True), near(False)))
    return _table(["Срез", "Ответов", "≥8 слов", "Ч → М ≥4", "М → Ч ≥4", "Ч → М 1–3",
                   "М → Ч 1–3", "С правками", "С правками при неполных границах"], rows)


def _overlap(group, legacy=False):
    """group consists of (language, article attempt) tuples, not segments."""
    parts = []
    for scope in SCOPES:
        entries = [a for lang, a in group if scope == "all" or lang == scope]
        data = [d for d in _measurements(entries, legacy) if d["words"]]
        parts.append(f'<h4>{scope.upper()} · проверено {len(data)} из {len(entries)}</h4>')
        if not data:
            continue
        rows = []
        for k in LEVELS:
            counts = [sum(d[f] >= k for d in data)
                      for f in ("longest", "content", "profile", "repeat", "repeat_disjoint")]
            covered = [d["coverage"][str(k)] for d in data]
            rates = [n / d["words"] for n, d in zip(covered, data, strict=True)]
            rows.append((f"≥{k}", counts[0], sum(covered), _pct(sum(rates) / len(rates)),
                         _pct(median(rates)), _pct(max(rates)), *counts[1:]))
        parts += [
            '<p class="small">Максимум общих слов подряд — ' + str(max(d["longest"] for d in data)) +
            '. Самый длинный внутренний повтор — ' + str(max(d["repeat"] for d in data)) + '.</p>',
            _table(["Слов", "Совпадения", "Позиций", "Среднее", "Медиана", "Максимум",
                    "Content", "Profile", "Повторы", "Без перекрытия"], rows),
        ]
    return "".join(parts)


_FLAGS = {
    "markup": "Разметка", "service": "Служебные фразы", "tags": "Технические метки",
    "slot": "Поля шаблона", "references": "Литература", "metadata": "Реквизиты",
    "abstract": "Аннотация или ключевые слова", "sections": "Типовые разделы",
    "repeat8": "Повтор от 8 слов", "repeat25": "Повтор от 25 слов",
}
_NAMES = {
    "digits": "Цифры", "punctuation": "Пунктуация", "brackets": "Открывающие скобки",
    "quotes": "Кавычки", "em_dash": "Тире —", "en_dash": "Тире –", "hyphen": "Дефис -",
    "colon": "Двоеточия", "semicolon": "Точки с запятой", "period": "Точки", "list": "Нумерация",
}


def _shape(rows):
    lengths, marks = [], []
    metrics = {k: [] for k in (*_FLAGS, *_NAMES)}
    for scope in SCOPES:
        subset = _slice(rows, scope)
        humans = [r["human"] for r in subset]
        articles = [r["attempts"][-1]["surface"] for r in subset]
        if not subset:
            lengths.append((scope.upper(), 0, *["—"] * 7))
            for values in metrics.values():
                values.extend(["—", "—"])
            continue
        ratio = [g["chars"]/h["chars"] for h, g in zip(humans, articles, strict=True)]
        by_word = [g["words"]/h["words"] for h, g in zip(humans, articles, strict=True) if h["words"]]
        lengths.append((scope.upper(), len(subset), median(h["chars"] for h in humans),
                        median(g["chars"] for g in articles), _pct(median(ratio)),
                        _pct(median(by_word)) if by_word else "—", sum(a < .5 for a in ratio),
                        sum(.8 <= a <= 1.2 for a in ratio),
                        sum(r["attempts"][-1]["raw_lines"] > 1 for r in subset)))
        for group in (humans, articles):
            for k in _FLAGS:
                metrics[k].append(sum(bool(d[k]) for d in group))
            for k in _NAMES:
                metrics[k].append(_fmt(sum(d[k] * 1000 / d["chars"] for d in group) / len(group)))
    for key, name in {**_FLAGS, **_NAMES}.items():
        marks.append((name, "Статей" if key in _FLAGS else "На 1 000 знаков", *metrics[key]))
    return "".join([
        "<h3>Длина и оформление итоговых статей</h3>",
        _table(["Срез", "Пар", "Знаки Ч", "Знаки М", "М/Ч в знаках", "М/Ч в словах",
                "М < 50 %", "М в 80–120 %", "М с переносом строки"], lengths),
        '<p class="small">Приведены медианы длин и медианы частных внутри пары. '
        'Пороги в двух предпоследних столбцах относятся к знакам. '
        'Переносы строк проверены в сыром ответе. Остальные признаки относятся к сохранённым статьям.</p>',
        _table(["Признак", "Мера", "RU Ч", "RU М", "EN Ч", "EN М", "ALL Ч", "ALL М"], marks),
        '<p class="small">Ч — человек, М — модель. В таблице приведены число статей с признаком '
        'либо средняя частота на 1 000 знаков с одинаковым весом статей. '
        'Регулярные выражения могут реагировать на имена, формулы и цитаты. '
        'Длина и диагностические признаки не меняют состав пар.</p>',
    ])


def html(rows: list[dict], selected: set[str]) -> str:
    """Render a self-contained fragment for the whole-article report."""
    eligible = [r for r in rows if r["status"] == "ok"]
    chosen = [r for r in eligible if r["source_id"] in selected]
    _check(len(chosen) == len(selected) and {r["source_id"] for r in chosen} == selected,
           "missing or duplicated selected pair")
    _check(len({r["synthetic"] for r in rows}) <= 1, "mixed real and synthetic results")
    group = [(r["lang"], r["attempts"][-1]) for r in chosen]
    rejected = [(r["lang"], a) for r in rows for a in r["attempts"]
                if a["stage"] == "article" and a["state"] == "rejected"]
    parts = ['<section id="quality"><h2>Проверка генерации</h2>']
    if rows and rows[0]["synthetic"]:
        parts.append("<p>Технический прогон на синтетических ответах.</p>")
    parts += [
        _outcomes(rows),
        f"<p>В итоговый состав вошло {len(chosen)} из {len(eligible)} пригодных пар. "
        "Совпадения проверены на полных статьях до разбиения на сегменты.</p>",
        "<h3>Совпадения с исходником и внутренние повторы</h3>",
        f"<p>Ответ отклонялся при совпадении с исходником от {SOURCE_WORDS} слов подряд или при повторе "
        f"от {REPEATED_WORDS} слов в ответе длиной от {2 * REPEATED_WORDS} слов. Повторяющиеся окна могут "
        "перекрываться. В основной проверке выделены цепочки букв и цифр после приведения регистра "
        "методом casefold. Пунктуация разделяет слова.</p>",
        '<p class="small">Пороги вложены. В столбцах совпадений и повторов указано число текстов. '
        'Каждая позиция слова модели в общих с оригиналом цепочках учитывается один раз на порог. '
        'Доли рассчитаны от всех слов соответствующего ответа. Content и Profile показывают, '
        'сколько ответов содержат одну и ту же цепочку в оригинале, указанном блоке и статье. '
        'Это не доказывает причину совпадения. Последний столбец требует неперекрывающихся повторов.</p>',
        _overlap(group),
    ]
    if len(eligible) != len(chosen):
        parts += ["<details><summary>Все пригодные пары до окончательного отбора</summary>",
                  _overlap([(r["lang"], r["attempts"][-1]) for r in eligible]), "</details>"]
    if rejected:
        parts += ["<details><summary>Отклонённые ответы на этапе статьи</summary>",
                  "<p>Единица учёта — ответ. Из всех отклонённых ответов проверены только завершённые "
                  "с непустой последовательностью слов. Несколько ответов могут иметь общий исходник.</p>",
                  _overlap(rejected), _passage_table(rejected), "</details>"]
    parts += [
        "<h3>Целые предложения и близкие фрагменты</h3>",
        '<p class="small">Дополнительная проверка с NFKC и casefold не влияет на отбор. '
        'В столбцах со стрелками приведено число ответов с полным предложением указанной стороны '
        'в другом тексте из числа ответов с доступными границами этой стороны. Ч — человек, М — модель. '
        'Учтено и последнее предложение. Тире означает, что проверок нет.</p>',
        _passage_table(group),
        '<p class="small">Проверка с правками выполняется при отсутствии общего фрагмента от 8 слов '
        'и целого предложения от 4 слов по доступным границам. Ищется окно из 12 слов оригинала '
        'с не более чем двумя вставками, удалениями или заменами слов. В последних столбцах показано '
        'число найденных случаев среди проверенных отдельно для полных и неполных данных о границах. '
        'Для поиска требуется минимум 12 слов в оригинале и 10 в ответе.</p>',
        "<details><summary>Историческая нормализация итоговых статей</summary>",
        "<p>Для сопоставления с ранними проверками перед casefold дополнительно применена Unicode NFKC. "
        "Она может сблизить разные способы записи знаков. Эта проверка не влияет на отбор.</p>",
        _overlap(group, legacy=True), "</details>", _shape(chosen), "</section>",
    ]
    return "".join(parts)
