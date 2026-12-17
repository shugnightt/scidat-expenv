"""First admissible full response, with separately hashed plain-text EN publication."""
import re
from .replay_quality import reason, _delivery
from research_protocol.delivery_audit import flags, project

_LABEL = re.compile(r'^(?:article )?title\s*:\s*', re.I)
_ISSUE = re.compile(
    r"^(?:certainly|of course|sure[!,.]|here (?:is|are)|below is|I (?:can[’']t|cannot|need|am unable)|as requested)\b"
    r"|\b(?:please (?:provide|send|supply|share)|your (?:request|instructions)|word count|as an ai|"
    r"end of (?:report|article|paper)|placeholder|full bibliographic entries would|purposely general to avoid|"
    r"this report is based solely on the data provided|as per the requirements|I cannot generate|"
    r"по вашему запросу|как языковая модель|предоставьте исходный текст|количество слов в тексте)\b"
    r"|\[(?:insert|missing|name|date|year|your|author|add|укажите|вставьте)\b", re.I)


def render_en(response):
    raw = response['raw']
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if re.fullmatch(r'(?:[-_*]{3,}|[| :\-]{3,}|\x60{3,}.*)', line):
            continue
        line = re.sub(r'^#{1,6}\s+|^>\s+', '', line)
        line = re.sub(r'^[*+]\s+', '- ', line)
        if line.count('|') >= 2 and (line.startswith('|') or line.endswith('|')):
            line = ' '.join(x.strip() for x in line.strip('|').split('|'))
        line = re.sub(r'\x60{1,2}([^\x60\n]+)\x60{1,2}', r'\1', line)
        for _ in range(3):
            line = re.sub(r'(?<!\w)\*{1,3}(?!\s)([^*\n]+?)(?<!\s)\*{1,3}(?!\w)', r'\1', line)
        lines.append(line)
    text = project(' '.join(' '.join(lines).split()))
    text = re.sub(r'(?<!\S)\*\*(?=[^\s*])', '', text)
    if re.findall(r'[^\W_]+', raw) != re.findall(r'[^\W_]+', text):
        raise ValueError('Lexical boundary changed')
    return _LABEL.sub('', text).replace(
        ' as per the requirements, but the intellectual foundations are acknowledged.',
        ', but the intellectual foundations are acknowledged.')


def _article(text, lang):
    if not text or _delivery(text, text) or flags(text)['narrow'] or re.search(
            r'\*\*|\x60|(?:^|\s)#{1,6}\s|\|[ :\-]{3,}\||\[[^]]{1,100}\]\(https?://', text):
        return 'layout_or_empty'
    if _ISSUE.search(text) or _LABEL.match(text):
        return 'service'
    latin = len(re.findall('[A-Za-z]', text))
    cyr = len(re.findall('[А-Яа-яЁё]', text))
    target, other = (latin, cyr) if lang == 'en' else (cyr, latin)
    if target < 40 or target <= other:
        return 'wrong_language'
    # Detect outright cycling, with no attempt to adjust ordinary style or length.
    words = re.findall(r'[^\W_]+', text.casefold())
    if len(words) >= 150:
        from collections import Counter
        if max(Counter(zip(*(words[i:] for i in range(50)))).values()) >= 3:
            return 'repeated_passage'
    return None


def reason_en(stage, response, source, screen):
    if stage == 'summary':
        return reason(stage, response, source, screen)
    if stage != 'article' or source['lang'] != 'en':
        raise ValueError('Bad EN stage')
    # The unmodified answer always stays in the transport journal.
    issue = reason(stage, response, source, screen)
    if issue and not issue.startswith('article_markdown_'):
        return issue
    try:
        text = render_en(response)
    except ValueError:
        return 'unsafe_layout_change'
    return _article(text, 'en')


def reason_ru(stage, response, source, screen, opening):
    issue = reason(stage, response, source, screen)
    if issue or stage == 'summary':
        return issue
    text = response['normalized']
    issue = _article(text, 'ru')
    if issue or stage == 'opening':
        return issue
    if not opening or stage != 'article':
        raise ValueError('Missing opening')
    return _article(opening + ' ' + text, 'ru')
