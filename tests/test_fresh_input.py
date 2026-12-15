from collections import Counter
import unittest

from research_protocol.fresh_input import PANELS, normalized, partition


def docs():
    return [dict(source_id=str(i), duplicate_group=str(i), elibID=str(i+1), sha256=str(i),
                 is_test=False, lang="ru" if i<300 else "en", quintile=1+(i%300)//60)
            for i in range(600)]


class FreshInputTest(unittest.TestCase):
    def test_strata_and_replay(self):
        rows = docs()
        result, roles = partition(rows)
        self.assertEqual((result, roles), partition(rows[::-1]))
        self.assertEqual([len(result[p]) for p in PANELS], [120,480])
        self.assertEqual(len(roles),600)
        for k, n in zip(PANELS,(1,5),strict=True):
            for lg in ("ru","en"):
                for q in range(1,6):
                    counts = Counter(d["role"] for d in roles.values() if
                                     d["panel"]==k and d["lang"]==lg and d["quintile"]==q)
                    self.assertEqual(counts, {"validation":n, "internal_test":n,
                                              "train":(12 if n==1 else 48)-2*n})

    def test_reject_test_and_overlap(self):
        for key in ("source_id","duplicate_group","elibID","sha256","is_test","quintile"):
            rows = docs()
            rows[0][key] = True if key=="is_test" else rows[-1][key]
            with self.assertRaises(ValueError):
                partition(rows)
        self.assertEqual(normalized("Ｔext\nПример"), normalized("text пример"))

    def test_refresh(self):
        from research_protocol.fresh_input import REFRESH, ORIGINAL
        rows = [r for i,r in enumerate(docs()) if i%60<24]
        result, roles = partition(rows,REFRESH)
        self.assertEqual((result, roles), partition(rows[::-1],REFRESH))
        self.assertEqual(list(result), ["refresh240-development-v1"])
        self.assertEqual(REFRESH.expected, {"ru":120,"en":120})
        self.assertEqual(REFRESH.prior, ((ORIGINAL.name,PANELS),))
        self.assertNotEqual(REFRESH.seed, ORIGINAL.seed)
        for lg in ("ru","en"):
            for q in range(1,6):
                cell = Counter(v["role"] for v in roles.values() if v["lang"]==lg and v["quintile"]==q)
                self.assertEqual(cell, {"train":20,"validation":2,"internal_test":2})
        for corrupted in (rows[:-1], [rows[1],*rows[1:]], docs()):
            with self.assertRaises(ValueError):
                partition(corrupted,REFRESH)
