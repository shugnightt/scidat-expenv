import unittest

from research_protocol.extract_overlap import split_words, trace


class PassageMatches(unittest.TestCase):
    def test_fragment_edges(self):
        h = "a b c d e f g h"
        d = trace(h,h,[[0,3],[8,11]],"d e f",True,3)
        self.assertEqual(d["h"],8)
        self.assertEqual(d["chosen"],0)
        self.assertEqual(d["rest"],0)
        self.assertEqual(d["boundary_only"],8)
        self.assertEqual((d["brief"],d["visible"],d["h_unseen"]),(3,3,5))
        self.assertEqual(d["longest"],8)

    def test_ambiguity_and_inheritance(self):
        h = "a b a b other"
        g = "a b a b"
        d = trace(h,g,[[0,3]],"",False,2)
        self.assertEqual((d["h"],d["chosen"],d["rest"],d["both"]),(4,4,4,4))
        self.assertEqual((d["visible"],d["h_unseen"]),(0,4))
        e = trace(h,g,[[0,3]],"b a",True,2)
        self.assertEqual((e["visible"],e["brief"],e["h_unseen"]),(4,2,0))

    def test_normalization_and_boundary(self):
        d = trace("А, Б! В.", "а б в", [], "",True,2)
        self.assertEqual((d["h"],d["other_only"],d["visible"]),(3,3,0))
        for spans in ([[0,4],[3,5]],[[0,3]],[[0,8]]):
            with self.assertRaises(ValueError):
                split_words("abcdef",spans)
