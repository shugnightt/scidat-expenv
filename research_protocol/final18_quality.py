"""Conservative English typesetting and whole-document delivery, revision 1.

Only the characters at declared offsets may disappear before the same
whitespace normalization used for both classes. Refuse ambiguous layouts.
In the isolated build this module is installed as generation.night18_quality.
"""
from collections import Counter
import re
from .replay_quality import reason, _delivery, _table

_LABEL = re.compile(r'^(?:(?:article )?title|название (?:статьи|текста))\s*:\s*', re.I)
_ISSUE = re.compile(
    r"^(?:certainly|of course|sure\b[!,.]|here (?:is|are)|below is|I (?:can[’']t|cannot|need|am unable)|as requested)\b"
    r"|\b(?:please (?:provide|send|supply|share)|your (?:request|instructions)|word count|as an ai|"
    r"end of (?:report|article|paper)|placeholder|full bibliographic entries would|purposely general to avoid|"
    r"this report is based solely on the data provided|as per the requirements|I cannot generate|"
    r"your (?:prompt|assignment)|provided (?:source text|prompt)|a comprehensive list of references"
    r"(?: would| should| can| is omitted)|references (?:have been |are )?omitted|"
    r"по вашему запросу|как языковая модель|предоставьте исходный текст|количество слов в тексте)\b"
    r"|\[(?:insert|missing|name|date|year|your|author|add|укажите|вставьте)\b", re.I)
_HEAD = re.compile(r"^[ \t]{0,3}(?P<sym>#{1,6})[ \t]+(?P<body>[^#\r\n]{1,400})[ \t]*$", re.M)
_SPAN = re.compile(
    r"(?<![\w*\\=+$^/])"
    r"(?P<sym>\*{1,2})(?P<body>[^*\n\r\t]{1,400}?)(?P=sym)(?![\w*])"
)
_WORD = re.compile(r"[^\W_]+")
_LETTERS = re.compile(r"[^\W_\d]{3,}")
_RISK = re.compile(r"[=$^\\{}|<>~\x60@#_±×÷∑∫∂≤≥≠→]|(?:\d|\s)[+/\-](?:\d|\s)|\d\s*:\s*\d")
_LAYOUT = re.compile(
    r"\*\*|\x60|(?:^|\s)#{1,6}\s|\|[ :\-]{3,}\||\[[^]]{1,100}\]\(https?://"
    r"|(?<!\w)__(?=\w)|(?:^|\s)(?:---|___)(?:\s|$)|(?<!\w)\*\S{1,80}\*(?!\w)"
)


def fold(text):
    return " ".join(text.split())


def edits(raw):
    """Return original Unicode offsets. Never remove titles, words, lists or tables."""
    if _table(raw) or re.search(r"(?m)^[ \t]*(?:[>+*][ \t]+|[-_*]{3,}\s*$|\|.+\||~{3,})", raw):
        raise ValueError("structured_layout")
    out = []
    for m in _HEAD.finditer(raw):
        body = m["body"].strip()
        if (not _LETTERS.search(body) or body.startswith(("!", "/", "<", "=", "$"))
                or re.match(r"(?:define|include|ifdef|pragma|!/)\b", body, re.I)):
            raise ValueError("unsafe_heading")
        out.append((*m.span("sym"), "heading"))
    for m in _SPAN.finditer(raw):
        body = m["body"]
        if (not _LETTERS.search(body) or _RISK.search(body) or body != body.strip()
                or raw[:m.start()].count("$") % 2
                or re.match(r"[ \t]*(?:[=+^*/<>]|[-+]\s*\d)", raw[m.end():])
                or re.search(r"[=+^*/<>][ \t]*$", raw[max(0,m.start()-12):m.start()])):
            raise ValueError("unsafe_emphasis")
        tag = "bold" if len(m["sym"]) == 2 else "italic"
        out.extend([(*m.span("sym"), tag), (m.end("body"), m.end(), tag)])
    return sorted(out)


def unmark(raw, changes, enable=None):
    parts, last = [], 0
    for i, j, kind in changes:
        if i < last or raw[i:j] != ("#" * (j-i) if kind == "heading" else "*" * (j-i)):
            raise ValueError("bad_offsets")
        parts.append(raw[last:i])
        if enable is not None and kind not in enable:
            parts.append(raw[i:j])
        last = j
    parts.append(raw[last:])
    return fold("".join(parts))


def render_en(response):
    raw = response["raw"]
    changes = edits(raw)
    text = unmark(raw, changes)
    if _WORD.findall(raw) != _WORD.findall(text) or re.sub(r"[\s*#]", "", raw) != re.sub(r"[\s*#]", "", text):
        raise ValueError("lexical_change")
    if "*" in text or _LAYOUT.search(text) or _delivery(text, text) or edits(text):
        raise ValueError("residual_markup")
    return text


def words(body):
    return _WORD.findall(body.casefold())


def grams(tokens, n):
    return zip(*(tokens[i:] for i in range(n)))


def _article(text, lang, source):
    if not text or _delivery(text, text) or _LAYOUT.search(text) or _SPAN.search(text):
        return "layout_or_empty"
    if _ISSUE.search(text) or _LABEL.match(text):
        return "service"
    latin = len(re.findall('[A-Za-z]', text))
    cyr = len(re.findall('[А-Яа-яЁё]', text))
    target, other = (latin, cyr) if lang == 'en' else (cyr, latin)
    if target < 40 or target <= other:
        return 'wrong_language'
    tokens = words(text)
    if len(tokens) >= 100 and max(Counter(grams(tokens, 50)).values()) >= 2:
        return "repeated_passage"
    if len(tokens) >= 50 and not set(grams(tokens, 50)).isdisjoint(grams(words(source["text"]), 50)):
        return "source_50"
    return None


def reason_en(stage, response, source, screen):
    if stage == 'summary':
        return reason(stage, response, source, screen)
    if stage != 'article' or source['lang'] != 'en':
        raise ValueError("Bad EN stage")
    issue = reason(stage, response, source, screen)
    if issue and not issue.startswith("article_markdown_"):
        return issue
    try:
        text = render_en(response)
    except ValueError as exc:
        return 'layout_' + str(exc)
    return _article(text, 'en', source)


def reason_ru(stage, response, source, screen, opening):
    issue = reason(stage, response, source, screen)
    if issue or stage == 'summary':
        return issue
    text = response['normalized']
    issue = _article(text, 'ru', source)
    if issue or stage == 'opening':
        return issue
    if not opening or stage != 'article':
        raise ValueError('Missing opening')
    return _article(opening + ' ' + text, 'ru', source)
