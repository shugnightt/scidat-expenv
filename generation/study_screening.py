"""Parse the author's two delimited blocks, retaining raw payloads in the journal."""
import re

SUMMARY_TOO_LONG = "summary_content_exceeds_50_percent_of_source"
SUMMARY_BLOCKS_INVALID = "summary_blocks_invalid"

def summary_length_screening(source_text,summary):
    size=len(' '.join(source_text.split()))
    msg=' '.join(summary.split())
    result=dict(normalization='single_spaces',source_chars=size,summary_chars=len(msg),
                content_chars=None,profile_chars=None,content_source_fraction=None,
                max_source_fraction=0.5,blocks_status='invalid',blocks_error='invalid_tags',
                label_format='user19_tags',reason=SUMMARY_BLOCKS_INVALID)
    match=re.fullmatch(r'<content>(.*?)</content>\s*<profile>(.*?)</profile>',msg)
    if not match or len(re.findall(r'</?(?:content|profile)>',msg))!=4:
        return result
    content,profile=(value.strip() for value in match.groups())
    if not content or not profile or not size:
        return result
    result.update(content_chars=len(content),profile_chars=len(profile),
        content_source_fraction=len(content)/size,blocks_status='ok',blocks_error=None,
        reason=SUMMARY_TOO_LONG if len(content)*2>size else None)
    return result

def admission(stage,response,source,screen):
    from .replay_quality import reason
    from .user19_quality import _article
    issue=reason(stage,response,source,screen)
    if issue:
        return issue
    msg=response['normalized']
    if stage=='summary':
        content=msg.split('</content>')[0][9:]
        lat=len(re.findall('[A-Za-z]',content))
        cyr=len(re.findall('[А-Яа-яЁё]',content))
        if (lat<=cyr if source['lang']=='en' else cyr<=lat):
            return 'wrong_summary_language'
        return None
    if stage!='article':
        raise ValueError('Unexpected stage')
    if re.search(r'</?(?:content|source|profile)>',msg,re.I):
        return 'leaked_tags'
    return _article(msg,source['lang'],source)
