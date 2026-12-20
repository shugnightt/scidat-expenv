"""Article checks shared by both languages. Only whitespace is folded."""
from collections import Counter
import re
from .replay_quality import _delivery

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

_SPAN = re.compile(
    r"(?<![\w*\\=+$^/])"
    r"(?P<sym>\*{1,2})(?P<body>[^*\n\r\t]{1,400}?)(?P=sym)(?![\w*])"
)
_WORD = re.compile(r"[^\W_]+")
_LAYOUT = re.compile(
    r"\*\*|\x60|(?:^|\s)#{1,6}\s|\|[ :\-]{3,}\||\[[^]]{1,100}\]\(https?://"
    r"|(?<!\w)__(?=\w)|(?:^|\s)(?:---|___)(?:\s|$)|(?<!\w)\*\S{1,80}\*(?!\w)"
)


SOURCE_WORDS = 30
REPEATED_WORDS = 50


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
    if len(tokens) >= 2 * REPEATED_WORDS and max(Counter(grams(tokens, REPEATED_WORDS)).values()) >= 2:
        return "repeated_passage"
    if len(tokens) >= SOURCE_WORDS and not set(grams(tokens, SOURCE_WORDS)).isdisjoint(
            grams(words(source["text"]), SOURCE_WORDS)):
        return f"source_{SOURCE_WORDS}"
    return None
