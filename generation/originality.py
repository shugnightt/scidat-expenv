"""Conservative source reuse screen. Record locations and counts, never excise text."""
from collections import defaultdict
import re
import unicodedata

VERSION = "source-passages-v1"
EXACT = 8
SENTENCE = 4
WINDOW = 12
ERRORS = 2
SEED = 4


def words(body):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC",body).casefold()))


def index(seq, size):
    result = defaultdict(list)
    for i in range(len(seq)-size+1):
        result[seq[i:i+size]].append(i)
    return result


def sentences(body, spans):
    """Retain the complete SaT spans, including the final unpunctuated piece."""
    from .passages import validate
    validate(body,spans)
    return [words(body[a:b]) for a,b in spans]


def full_sentences(units, target):
    """A complete source unit can occur *inside* a target sentence."""
    positions = index(target,1)
    out = []
    for order,unit in enumerate(units):
        if not unit:
            continue
        for start in positions.get(unit[:1],()):
            if target[start:start+len(unit)]==unit:
                # The unit, not the number of copies, is the counting unit.
                out.append((order,start,len(unit)))
                break
    return out


def prefix_cost(a,b):
    """Cost and length of a minimum Levenshtein alignment to a prefix of b."""
    current = list(range(len(b)+1))
    for i,token in enumerate(a,1):
        previous,current = current,[i]
        for j,other in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(token!=other)))
    return min((v,n) for n,v in enumerate(current))


def close_window(h,g,h4):
    """Find a witness for <=2 word edits in ANY 12-word H window, even across stops.

    At least ten matched H words in at most three contiguous runs imply one
    exact four-word anchor. Align the two flanks independently around each
    possible anchor, allowing variable G lengths and free external endpoints.
    """
    if len(h)<WINDOW or len(g)<WINDOW-ERRORS:
        return None
    for j in range(len(g)-SEED+1):
        for i in h4.get(g[j:j+SEED],()):
            for start in range(max(0,i+SEED-WINDOW),min(i,len(h)-WINDOW)+1):
                left = i-start
                a,n = prefix_cost(h[start:i][::-1],g[max(j-left-ERRORS,0):j][::-1])
                if a>ERRORS:
                    continue
                right = WINDOW-left-SEED
                b,m = prefix_cost(h[i+SEED:start+WINDOW],g[j+SEED:j+SEED+right+ERRORS])
                if a+b<=ERRORS:
                    return dict(h=start,g=j-n,h_words=WINDOW,g_words=n+SEED+m,edits=a+b)
    return None


def maximal(h,g,h4):
    """All maximal exact matches of four or more words, in lexical coordinates."""
    hits = []
    for j in range(len(g)-SEED+1):
        for i in h4.get(g[j:j+SEED],()):
            if i and j and g[j-1]==h[i-1]:
                continue
            n = SEED
            while i+n<len(h) and j+n<len(g) and h[i+n]==g[j+n]:
                n+=1
            hits.append((i,j,n))
    return sorted(hits,key=lambda hit:(-hit[-1],hit[1],hit[0]))


def screen(h,g,h_units,g_units=()):
    """Normalized words and distinct SaT units as tuples of words.

    Missing units must be recorded by the caller. A positive flag is grounds
    to withhold, not proof of copying. A negative flag is not an authorship test.
    """
    if not h or not g:
        raise ValueError("No lexical content to check")
    h4 = index(h,SEED)
    common = maximal(h,g,h4)
    longest = common[0][-1] if common else 0
    direct = full_sentences(h_units,g)
    reverse = full_sentences(g_units,h)
    reasons = []
    if longest>=EXACT:
        reasons.append("exact")
    if any(n>=SENTENCE for _,_,n in direct):
        reasons.append("source_unit")
    if any(n>=SENTENCE for _,_,n in reverse):
        reasons.append("target_unit")
    close = None if reasons else close_window(h,g,h4)
    if close:
        reasons.append("near")
    return dict(words=len(g),longest_ge4=longest,runs=common,source_units=direct,
                target_units=reverse,near_only=close,flags=reasons)


def covered(runs,n):
    return len({p for _,j,size in runs if size>=n for p in range(j,j+size)})


def path_positions(h,s,g,n=EXACT):
    """G positions with the *same* exact n-gram in H, S and G."""
    hs = set(index(h,n)).intersection(index(s,n))
    return len({p for j in range(len(g)-n+1) if g[j:j+n] in hs for p in range(j,j+n)})
