import unittest

import numpy as np
from research_protocol.edition_effects import compare, reuse, delivery


class Editor(unittest.TestCase):
    def test_strictly_wins_against_both(self):
        def row(t,d,k=2.):
            return [t,abs(d),k,1.,d]
        p = np.array([row(4,-3,3),row(3,4,4),row(1,1)])
        q = p.copy()
        q[2] = row(3,1)  # tie with second draft
        r = p.copy()
        r[2] = row(1,-3)  # tie with first draft
        s = compare(p,np.stack([p,q,r]))
        self.assertEqual(s["both_controls"],dict(point=True,joint=1,marginal=[2,2,3],and_w1=0))
        self.assertEqual((s["first"]["joint"],s["second"]["joint"]),(2,2))

    def test_overlapping_drafts(self):
        words = tuple("abcdefghijklmnopqr")
        p = reuse(words[:13],words[4:],words)
        self.assertEqual([p[k] for k in ("first","second","both","either")],[13,14,9,18])
        self.assertEqual(p["same10"],0)

    def test_editing_word_is_only_a_signal(self):
        h = "An original text"
        self.assertFalse(delivery("Some text.",h)["mentions"])
        for text in ("В этом черновике не всё.", "Draft 2 might contain errors."):
            d = delivery(text,h)
            self.assertTrue(d["mentions"])
            self.assertEqual(d["chars"],len(text))
