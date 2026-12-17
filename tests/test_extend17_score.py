import unittest

from generation.records import digest
from pipeline.io import hexdigest
from research_protocol.extend17_score import before_balance, complete, english_protocol


def parent(i, lang="en"):
    sid = str(i)
    return dict(source_id=sid, lang=lang, quintile=(i % 5) + 1, status="ok",
                rank_sha256=hexdigest(("scidat.balance.v1:42:" + sid).encode()),
                sha256="h" + sid, duplicate_group="d" + sid)


class TestExtension(unittest.TestCase):
    def test_fill_by_source_only(self):
        baseline = [parent(i) for i in range(29)]
        candidates = [parent(i) for i in range(30, 90)]
        selected = complete(baseline, candidates)
        self.assertEqual(selected[:29], baseline)
        self.assertEqual(selected, complete(baseline, candidates[::-1]))
        for q in range(1, 6):
            self.assertEqual(sum(r["quintile"] == q for r in selected), 12)
        with self.assertRaises(ValueError):
            complete(baseline, [baseline[0], *candidates])
        with self.assertRaises(ValueError):
            complete(baseline, candidates[:30])

    def test_restore_only_balance(self):
        docs = [parent(0, "ru"), parent(1, "ru"), parent(5), parent(6)]
        # The second EN lacks a valid observation, the second RU is removed for balance.
        official = [docs[0], docs[2]]
        entries, data = [], {}
        for i, d in enumerate(docs):
            sid = d["source_id"]
            status, reason = ("ok", "") if d in official else (
                "excluded", "language_balance" if i == 1 else "invalid")
            entries.append(dict(d, status=status, reason=reason, source_sha256="h" + sid,
                                article_sha256="g" + sid, human_status="ok", generated_status="ok"))
            for side, prefix in (("human", "h"), ("generated", "g")):
                data[sid, side] = dict(d, origin=side, text_sha256=prefix + sid,
                                       pair_id=sid, official=d in official)
        restored = before_balance(docs, entries, data, official, "test")
        self.assertEqual([x["source_id"] for x in restored], ["0", "1", "5"])
        self.assertFalse(data["1", "generated"]["official"])
        self.assertEqual(entries[1]["reason"], "language_balance")
        data["1", "generated"]["status"] = "invalid"
        with self.assertRaises(ValueError):
            before_balance(docs, entries, data, official, "test")

    def test_template_binding(self):
        pair = dict(summary={"en": "a"}, article={"en": "b"})
        cfg = dict(model="m", seed=42, reasoning_effort="low", article_max_completion_tokens=65536)

        def stamp(p, c):
            return english_protocol(dict(pair=p, config=c, synthetic=False, pair_sha256=digest(p)))

        old = stamp(pair, cfg)
        self.assertEqual(old, stamp(dict(pair, id="new"), dict(cfg, article_sampling={})))
        self.assertNotEqual(old, stamp(dict(pair, article={"en": "c"}), cfg))
        self.assertNotEqual(old, stamp(pair, dict(cfg, article_sampling={"top_p": 0.85})))
        self.assertNotEqual(old, stamp(pair, dict(cfg, article_reasoning_effort="max")))


if __name__ == "__main__":
    unittest.main()
