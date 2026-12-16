"""Deterministic delivery checks for replay. Portable, with no modelling dependencies.

Return the first reason in protocol order. Never edit a response, inspect an
outcome metric, or compare alternatives. The caller owns retry limits and
the complete attempt record. Checks use raw lines before whitespace folding.
"""
import re


_STAGES = ("summary", "article", "opening", "continuation")
_HEADING = re.compile(r"(?:^[ \t]{0,3}#{1,6}|(?<!\S)#{2,6})[ \t]+(?=[^\s#])", re.M)
_BOLD = re.compile(r"(?<![\w*\\])\*\*(?!\s)([^*\r\n]+?)(?<!\s)\*\*(?![\w*])")
_FENCE = re.compile(r"^[ \t]{0,3}(?:\x60{3,}|~{3,})[\w.+#-]*[ \t]*$", re.M)
_RULE = re.compile(r"^[ \t]{0,3}(?:-{3,}|\*{3,}|_{3,})[ \t]*$", re.M)
_CELL = re.compile(r":?-{3,}:?")

# Require a delivery phrase, not just a greeting, a stance word such as
# "Конечно", or a scientific statement about insufficient evidence.
_CHAT = re.compile(
    r"^(?:(?:конечно|хорошо|разумеется|certainly|sure|of course)[,!.\s]+)?"
    r"(?:"
    r"(?:вот|ниже (?:привожу|представляю|привед[её]н[ао]?|представлен[ао]?)) "
    r"(?:(?:ваш[аи]?|готов[а-яё]+|запрошенн[а-яё]+|подготовленн[а-яё]+) ){0,2}"
    r"(?:текст|статья|вариант|работа|продолжение|ответ)(?:[.:!]| по вашему (?:запросу|заданию)\b)"
    r"|(?:готовый текст|текст по вашему запросу|итоговый ответ|final answer):"
    r"|(?:as requested, )?(?:here(?: is|['’]s)|below is) "
    r"(?:(?:the|your|a) )?(?:(?:requested|completed|finished|revised|prepared) ){0,2}"
    r"(?:text|article|draft|continuation|response|paper|essay)(?:[.:!]| (?:you requested|as requested)\b)"
    r"|(?:извините,? (?:но )?)?я не могу (?:выполнить (?:ваш запрос|это задание)"
    r"|написать (?:этот|запрошенный) текст)\b"
    r"|(?:i(?: am|['’]m) sorry,? (?:but )?)?i (?:cannot|can['’]t) "
    r"(?:fulfil[l]? (?:this|your) request|complete (?:this|your) (?:task|request|assignment)"
    r"|write the requested (?:article|text))\b"
    r")", re.I,
)


def _table(raw):
    """A Markdown heading row and corresponding delimiter cells, not bare pipes."""
    previous = ""
    for line in raw.splitlines():
        if "|" in line and "|" in previous and "---" in line:
            cells = line.strip().strip("|").split("|")
            if (len(cells) >= 2 and all(_CELL.fullmatch(c.strip()) for c in cells)
                    and len(previous.strip().strip("|").split("|")) == len(cells)):
                return True
        previous = line
    return False


def _delivery(raw, text):
    # Keep ordinary citations, hyperlinks, lists, technical names, formulae and
    # isolated punctuation. Asterisks must actually surround alphabetic text.
    raw = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if _CHAT.match(text.lstrip("\ufeff ")):
        return "chat_wrapper"
    if _HEADING.search(raw):
        return "markdown_heading"
    if any(any(c.isalpha() for c in m[1]) for m in _BOLD.finditer(raw)):
        return "markdown_bold"
    if _FENCE.search(raw):
        return "markdown_fence"
    if _table(raw):
        return "markdown_table"
    if _RULE.search(raw):
        return "markdown_rule"
    return None


def reason(stage, response, source, screen):
    """Use the caller's exact historical screening function for ordinary notes.

    A nonstandard intermediate message (screen=None) only needs a complete,
    nonempty response. Screen errors and damaged records must abort verification,
    rather than be converted into opportunities for another generation.
    """
    if stage not in _STAGES:
        raise ValueError("Unknown replay stage")
    meta = response["meta"]
    raw, text = response["raw"], response["normalized"]
    if " ".join(raw.split()) != text:
        raise ValueError("Response normalization mismatch")
    if meta["finish_reason"] == "length":
        return stage + "_length_limit_" + ("partial" if text else "no_text")
    if meta["finish_reason"] != "stop" or meta.get("status", "complete") != "complete":
        return stage + "_not_complete"
    if stage == "summary" and screen is not None:
        return screen(source["text"], text)["reason"]
    if not text:
        return stage + "_empty"
    if stage == "summary":
        return None
    issue = _delivery(raw, text)
    return stage + "_" + issue if issue else None
