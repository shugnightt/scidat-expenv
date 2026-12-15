import itertools
from random import Random
import unittest

from generation.originality import (close_window, covered, full_sentences, index, path_positions,
                                     screen, sentences, words)
from research_protocol.writing import coverage, words as legacy


def distance(a,b):
    # Independent reference, unbanded matrix for the *entire* strings.
    d = [[max(i,j) for j in range(len(b)+1)] for i in range(len(a)+1)]
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):
            d[i][j] = min(d[i-1][j-1]+int(x!=y),d[i-1][j]+1,d[i][j-1]+1)
    return d[-1][-1]


def brute(a,b):
    for i in range(len(a)-11):
        for n in range(10,15):
            for j in range(len(b)-n+1):
                if distance(a[i:i+12],b[j:j+n])<=2:
                    return True
    return False


class Originality(unittest.TestCase):
    def test_short_whole_embedded(self):
        src = "Начало. Река здесь меняет русло! Конец"
        spans = [[0,7],[8,src.index("!")+1],[src.index("Конец"),len(src)]]
        units = sentences(src,spans)
        self.assertEqual(units[1],words("Река здесь меняет русло"))
        goal = words("мы заметили, что река — здесь меняет русло, хотя и редко.")
        r = screen(words(src),goal,units)
        self.assertEqual(r["source_units"],[(1,3,4)])
        self.assertEqual(r["flags"],["source_unit"])
        self.assertEqual(screen(goal,words(src),[],units)["flags"],["target_unit"])
        with self.assertRaises(ValueError):
            sentences(src,spans[1:])

    def test_lexical(self):
        raw = "А́БВ _ И.Т.Д. ² 　ＰＨＤ 4.3 «ß» ёж!"
        self.assertEqual(words(raw),tuple(legacy(raw)))
        self.assertIn("phd",words(raw))
        self.assertEqual(full_sentences([(),("yes",),("of","the")],words("yes of the of the")),[(1,0,1),(2,1,2)])
        self.assertFalse(screen(words("the end"),words("the end"),[words("the end")])["flags"])
        with self.assertRaises(ValueError):
            screen(words("x"),(),[])

    def test_overlap_not_double_counted(self):
        a,b = words("a b c d e f g h x a b c d e f g i"),words("a b c d e f g h")
        r = screen(a,b,[])
        self.assertEqual(r["flags"],["exact"])
        self.assertEqual(covered(r["runs"],4),8)
        self.assertIsNone(r["near_only"])
        self.assertEqual(path_positions(words("a b c d e"),words("c d e f g"),words("a b c d e f g"),4),0)
        self.assertEqual(path_positions(a,a,b,4),8)

    def test_near_without_exact(self):
        a = tuple(range(12))
        b = a[:3]+("new",)+a[4:8]+a[9:]
        r = screen(a,b,[])
        self.assertEqual(r["flags"],["near"])
        self.assertEqual(r["near_only"]["edits"],2)

    def test_every_pair_of_edits(self):
        a = tuple(range(12))
        for i,j in itertools.combinations(range(12),2):
            for x,y in itertools.product((("a",),(),("b","c")),repeat=2):
                part = lambda pos,p: (pos,"new") if len(p)==2 else p
                b = (98,)+a[:i]+part(i,x)+a[i+1:j]+part(j,y)+a[j+1:]+(99,)
                self.assertIsNotNone(close_window(a,b,index(a,4)),(i,j,x,y,b))

    def test_random_reference(self):
        rng = Random(107)
        for rep in range(160):
            a = tuple(rng.randrange(4) for _ in range(rng.randint(12,17)))
            b = list(a) if rep%2 else [rng.randrange(4) for _ in range(rng.randint(8,19))]
            for _ in range(rng.randrange(1,9)):
                j = rng.randrange(len(b))
                b[j:j+1] = [rng.randrange(4) for _ in range(rng.randrange(3))]
            b = tuple(b)
            r = screen(a,b,[])
            for size in (4,5,8,10,12):
                self.assertEqual(covered(r["runs"],size),coverage(b,a,size))
            hit = close_window(a,b,index(a,4))
            self.assertEqual(bool(hit),brute(a,b))
            if hit:
                i,j = hit["h"],hit["g"]
                self.assertEqual(distance(a[i:i+12],b[j:j+hit["g_words"]]),hit["edits"])
