"""Reconstructed V9–V16 conditions. No original prompts survive in this checkout.

Use parameters() before str.format. It handles the variable part of the treatment,
including V12's bounded glossary and V16's Russian word targets. See replay-early16.md.
"""

import re


_BOUND = """Подготовь сжатые материалы для новой научной работы. Язык обоих блоков — {language}. Используй только сведения из переданного текста. Начни с метки «{content_label}:», затем один раз поставь «{profile_label}:». Перед метками ничего не добавляй.

В первом блоке свяжи каждое существенное положение с тем наблюдением, методом или доводом, на котором оно основано. В той же записи назови объект, условия, ограничения и точные обозначения. Для чисел сохрани единицы, группу и основание сравнения. Отделяй сделанное от предполагаемого, а авторское суждение от чужого. Оставляй внутритекстовые ссылки в исходной записи рядом с тем тезисом, к которому они относятся. Не собирай указатели в отдельный список.

Передавай мысли своими словами. Объедини повторы и сохрани разные основания выводов. Ориентир для содержания — {content_length_target} знаков с пробелами, верхняя граница — половина исходного текста. Во втором блоке кратко опиши жанр, способ аргументации, композицию, регистр и синтаксис.

Исходный материал

{text}"""

_START = """Напиши самостоятельный научный текст. Язык работы — {language}. Опирайся на содержание, а указания о жанре, композиции, позиции автора и манере письма используй при изложении. Оставь сам профиль за пределами работы.

Сохраняй связь каждого результата с его основанием. Объясняй условия, при которых верен вывод. У числа оставь его единицы и предмет измерения, у сопоставления — признак и сравниваемые объекты. Свяжи каждую заимствованную позицию с её автором и перенеси соответствующие внутритекстовые ссылки без перенумерации. Не придумывай фактов, наблюдений, ссылок или цитат. Раскрой ход рассуждения своими словами. Не упоминай задание и конспект.

"""
_COLLEAGUES = """Пиши для коллег своей специальности. Разверни методы, наблюдения, условия вывода и сопоставления там, где они поддержаны материалом. Поясни, как промежуточные результаты меняют понимание вопроса. Избегай повторов ради объёма."""
_NOTES = "\n\nМатериалы для работы\n\n{text}"
_CHARS = _START + """Развей тему в объёме полноценной работы. Исходный материал насчитывал около {source_length} знаков с пробелами. Ориентируйся на этот масштаб.""" + _NOTES
_WORDS = _START + _COLLEAGUES + "\n\nОриентировочная длина — {words} слов." + _NOTES
_REGISTER = _START + _COLLEAGUES + """

Ориентиры объёма — {words} слов и {source_length} знаков с пробелами. При возвращении к уже названному объекту пользуйся устойчивым обозначением. Возможный словарь содержит повторяющиеся слова и сочетания с указанием третей текста. Выбирай только уместные выражения, не выводи из словаря новых сведений. Ориентируйся на особенности начала и речи, не повторяй служебные пометки.""" + _NOTES

_PARTS = """Составь конспект для научного автора. Язык обоих блоков — {language}. Верни ровно два блока. Начни первый с «{content_label}:», второй с «{profile_label}:». Используй каждую метку один раз.

Раздели содержание примерно на {words} смысловых частей. Между соседними частями первого блока поставь один знак ◇. В каждой части кратко свяжи предмет с доводами и конкретными наблюдениями, сохрани границы выводов, термины, значимые числа и принадлежность мнений. Оставь ссылки рядом с соответствующими утверждениями. Передай материал своими словами без новых фактов. Отведи больше места сложным связям. Общий ориентир для первого блока — {content_length_target} знаков с пробелами, максимум — половина исходного текста.

Во втором блоке кратко опиши жанр, композицию, начальную рубрику при её наличии, характер аргументации, пунктуацию и употребление именных сочетаний.

Исходный материал

{text}"""

_PARTS_EN = """Prepare notes for a scientific author. Write both blocks in English. Return exactly two blocks. Start the first with “Content:” and the second with “Profile:”. Use each label once.

Organize the content into about {words} meaningful parts. Put one ◇ between adjacent parts in the first block. In each part connect the subject to its supporting reasoning and observations. Preserve the limits of the conclusions, terminology, significant numbers and attribution. Keep citations with the corresponding claims. Use your own words and introduce no new facts. Allow more space for complex relationships. Aim for {content_length_target} characters including spaces in the first block, with a ceiling of half the original text.

In the second block briefly describe the genre, organization, opening section heading if present, argument, punctuation and use of noun phrases.

Source material

{text}"""

_SECTIONS = _START + """Ориентировочная длина работы — {words} слов. Разверни каждую смысловую часть конспекта в связное изложение. Варьируй объём частей в зависимости от их содержания и связывай их по ходу рассуждения. Учитывай характер начала, пунктуацию и употребление именных сочетаний в профиле. """
_MARKED = _SECTIONS + "Знак ◇ в содержании разделяет части конспекта." + _NOTES
_PARAGRAPHS = _SECTIONS + "Границы абзацев в содержании разделяют части конспекта." + _NOTES


def _arm(notes, writer, first_effort, writer_effort, note, english=None):
    def forms(ru, en):
        return {lang: {"system": "", "text": text} for lang, text in (("ru", ru), ("en", en))}

    return dict(summary=forms(notes, english or notes), article=forms(writer, writer),
                first=first_effort, writer=writer_effort, kind="summary",
                note="Reconstruction. " + note)


ARMS = {
    "v09": _arm(_BOUND, _CHARS, "max", "max",
                "Bind evidence and citations locally. Give the writer a character target."),
    "v10": _arm(_BOUND, _WORDS, "max", "max",
                "Keep V9 notes. Write for colleagues with a word target."),
    "v11": _arm(_BOUND, _WORDS, "max", "low",
                "Same prompts as V10. Change only the writer's reasoning effort."),
    "v12": _arm(_BOUND, _REGISTER, "max", "low",
                "V9 notes plus an approximate bounded glossary, register cues and two length targets."),
    "v13": _arm(_PARTS, _MARKED, "low", "low",
                "Divide evidence into parts and budget words and estimated sentences per part."),
    "v15": _arm(_PARTS, _PARAGRAPHS, "low", "low",
                "English notes instruction for EN. Pass part boundaries as paragraphs to the writer.",
                english=_PARTS_EN),
    "v16": _arm(_PARTS, _PARAGRAPHS, "low", "low",
                "Scale all three Russian writer targets by 1.60. EN is identical to V15.",
                english=_PARTS_EN),
}
# V14 was a different parser for V13 outputs. This replay uses a common screen.
ALIASES = {"v14": "v13"}


_STOP = set("и в во на у по о от из а к с со что для как или не это за при то the an a of on in and "
            "or for to with as is are from that by at be was this".split())
_WORD = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*")
_PROFILE = re.compile(r"(?<!\w)(?:Профиль|Profile)\s*:", re.I)


def _glossary(raw, content):
    """Approximate the V12 procedure, with no external corpus or ranking by outcomes."""
    source = " ".join(raw.split())
    size = len(source)
    budget = min(size * 65 // 1000, 1200, size // 2 - len(content))
    if budget <= 0:
        return ""
    known = set(_WORD.findall(content.casefold()))
    tokens = list(_WORD.finditer(source))
    candidates = {}
    for i, start in enumerate(tokens):
        for j in range(i, min(i + 4, len(tokens))):
            if j > i and source[tokens[j - 1].end():tokens[j].start()] != " ":
                break
            term = source[start.start():tokens[j].end()]
            if len(term) > budget or not any(c.isalpha() for c in term):
                continue
            key = term.casefold()
            if key not in candidates:
                meaningful = set(_WORD.findall(key)) - _STOP
                if not meaningful or 2 * len(meaningful & known) < len(meaningful):
                    continue
                candidates[key] = (term, [])
            candidates[key][1].append(start.start())
    ranked = []
    for term, offsets in candidates.values():
        span = offsets[-1] - offsets[0]
        if span * 100 < size * 4:
            continue
        thirds = sorted({1 + p * 3 // size for p in offsets})
        tag = ",".join(map(str, thirds))
        ranked.append((-len(thirds), -span, -len(term.split()), offsets[0], f"{term} [{tag}]"))
    result = []
    for *_, item in sorted(ranked):
        if len(" · ".join([*result, item])) <= budget:
            result.append(item)
            if len(result) == 30:
                break
    return " · ".join(result)


def _register(raw, lang):
    """Coarse surface proxies. No spans from the source are embedded in these cues."""
    start = re.match(r"\s*(?:\d+[.)]?\s+)?(?:введение|методы|результаты|обзор|"
                     r"introduction|methods|results|background)\b", raw, re.I)
    words = raw.casefold().split()
    noun_links = sum(w == "of" if lang == "en" else w.endswith(("ого", "его", "ой", "ых", "их"))
                     for w in words)
    punctuation = sum(raw.count(c) for c in ",:;—")
    return ("Начальная рубрика " + ("обнаружена" if start else "не выявлена")
            + ". Пунктуация " + ("частая" if 10 * punctuation >= len(words) else "редкая")
            + ". Признаки именных связей " + ("частые." if 25 * noun_links >= len(words) else "редкие."))


def parameters(key, lang, stage, params, source_text):
    """Adapt only the format parameters. Preserve both the inputs and the raw reply."""
    key = ALIASES.get(key, key)
    if key not in ARMS or lang not in ("ru", "en") or stage not in ("summary", "article"):
        raise ValueError("Invalid early replay condition")
    out = dict(params)
    if key in ("v09", "v10", "v11"):
        return out
    parts = key in ("v13", "v15", "v16")
    if stage == "summary":
        if parts:
            # This placeholder means number of planned parts on the first stage only.
            out["words"] = max(2, min(16, round(len(out["text"].split()) / 340)))
        return out
    if not source_text:
        raise ValueError("Early writer context requires the original source for deterministic cues")
    notes = out["text"]
    before_profile = _PROFILE.split(notes, maxsplit=1)[0]
    content = re.sub(r"^(?:Содержание|Content)\s*:\s*", "", before_profile.strip(), flags=re.I)
    content = " ".join(content.split())
    if key == "v12":
        terms = _glossary(source_text, content)
        cues = _register(source_text, lang)
        out["text"] = notes + "\n\n" + cues + ("\nСловарь\n" + terms if terms else "")
        return out
    count = 1 + content.count("◇")
    words = len(source_text.split())
    sentences = max(1, len(re.findall(r"[.!?…]+(?:\s+|$)", source_text)))
    mean = min(32, max(12, words / sentences))
    per_part = words / count
    targets = [words, round(per_part), round(per_part / mean)]
    if key == "v16" and lang == "ru":
        targets = [round(1.60 * n) for n in targets]
    out["words"], per_part, sentences_per_part = targets
    if key in ("v15", "v16"):
        notes = re.sub(r"\s*◇\s*", "\n\n", notes)
    out["text"] = (f"Ориентиры на одну часть — {per_part} слов и {sentences_per_part} предложений.\n\n"
                   + notes)
    return out
