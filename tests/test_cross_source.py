from itertools import combinations
from random import Random
import unittest

from research_protocol.cross_source import Join, distribution, normalized, shingles


class CrossSource(unittest.TestCase):
    def test_exact_boundary_and_unicode(self):
        a = "Ａ б и я а 5 6 7"
        b = a+" 8"
        rows = [a,b,a+" 8 9","a Б И Я А 5 6 7", "a","A", "B"]
        index = Join()
        for i,s in enumerate(rows):
            index.add(i,s)
        self.assertEqual(len(shingles(a)),4)
        self.assertEqual([(e["left"],e["right"]) for e in index.links],[(0,1),(1,2),(0,3),(1,3),(4,5)])
        self.assertTrue(index.links[2]["exact"])
        self.assertTrue(index.links[-1]["exact"])

    def test_brute_force(self):
        rng = Random(31)
        texts = []
        for n in range(10,106,5):
            words = [str(rng.randrange(9)) for _ in range(n)]
            for j in range(7):
                texts.append(" ".join(words[j:]+[str(j)]*j))
        index, direct = Join(), []
        sets = list(map(shingles,texts))
        for k,t in enumerate(texts):
            index.add(k,t)
        for i,j in combinations(range(len(texts)),2):
            a,b = sets[i],sets[j]
            if normalized(texts[i])==normalized(texts[j]) or (a|b and len(a&b)/len(a|b)>=.8):
                direct.append((i,j))
        self.assertGreater(len(direct),50)
        self.assertEqual(sorted((e["left"],e["right"]) for e in index.links),direct)

    def test_external_only_probed(self):
        index = Join()
        for j in range(3):
            index.add(j,"one two three four five",j==0)
        self.assertEqual(index.probes,2)
        self.assertEqual(index.candidates,2)
        self.assertEqual([e["left"] for e in index.links],[0,0])

    def test_character_categories(self):
        d = distribution([dict(text="– —",lang="en",label=1),dict(text=" - ",lang="en",label=1)])
        self.assertEqual(d["en/1"],dict(n=2,dash=1,em=1,en=1,hyphen=1,space_hyphen=1))
