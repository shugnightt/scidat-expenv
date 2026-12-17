"""Synthetic, unordered panel tests. No network or original documents."""
import unittest
from collections import Counter

from research_protocol.extend17_v10 import select


class Extension(unittest.TestCase):
    def setUp(self):
        self.items = []
        self.roles = {}
        for lang in ("ru", "en"):
            for q in range(1, 6):
                for i in range(8):
                    sid = f"{lang}-{q}-{i}"
                    entry = dict(source_id=sid, lang=lang, quintile=q, text=sid, sha256=sid,
                                 duplicate_group=sid, is_test=i==6)
                    self.roles[sid] = dict(entry, role="dev" if i==7 else "train")
                    self.items.append(entry)

    def test_strata(self):
        blocked = [self.items[0],dict(self.items[1], text="  EN-2-2 ")]
        a = select(self.items, self.roles, blocked)
        b = select(list(reversed(self.items)), self.roles, blocked)
        self.assertEqual(a,b)
        self.assertEqual(Counter((s["lang"],s["quintile"]) for s in a),
                         {(l,q):4 for l in ("ru","en") for q in range(1,6)})
        self.assertFalse(any(s["is_test"] or self.roles[s["source_id"]]["role"]!="train" or
                             s["source_id"] in {"ru-1-0","ru-1-1","en-2-2"} for s in a))

    def test_no_silent_replacement(self):
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            select(self.items,self.roles,self.items[:3])

    def test_membership_guard(self):
        self.roles["en-4-1"]["duplicate_group"]="other"
        with self.assertRaisesRegex(ValueError,"Role drift"):
            select(self.items,self.roles,self.items[:1])
