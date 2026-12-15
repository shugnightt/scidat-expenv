import unittest

from generation.originality import words
from research_protocol.serial_effects import actual, local, matched, natural


class Boundaries(unittest.TestCase):
    def test_exact(self):
        for size in (5,80):
            x = tuple(str(i) for i in range(size))
            j = local(x+x,size,size)
            self.assertEqual((j["cosine"],j["jaccard"],j["repeated5"]),(1,1,1))
            self.assertEqual(local(x+("word",)*size,size,size)["cosine"],0)
            self.assertIsNone(local(x+x,size-1,size))

    def test_nearest_with_tie_and_overlap(self):
        x = tuple("abcd"*10)
        self.assertEqual(matched(x,[18,22],.5,w=4)["pos"],18)
        self.assertEqual(matched(x,[5,6,25,30],.5,20,4)["pos"],30)
        self.assertIsNone(matched(x,[3,4,8],.5,6,4))

    def test_sentence_alignment(self):
        self.assertEqual(natural(("я","ты"),[("я",),(),("ты",)]),[1])
        self.assertIsNone(natural(("we",),[("w",),("e",)]))
        self.assertIsNone(natural((),None))

    def test_turn(self):
        a = "Первая часть. " + " ".join(str(i) for i in range(50))+"."
        i,j = actual(a+" "+a,len(a))
        self.assertEqual(i,len(words(a)))
        self.assertEqual((j["echo10"],j["echo50"]),(i,i))
        self.assertTrue(j["marked"] and j["previous_stop"])
