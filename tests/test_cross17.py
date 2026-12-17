import unittest
from unittest.mock import patch
from pathlib import Path

from research_protocol.cross17 import sample
from research_protocol.cross17_generation import generate


def make(i):
    return dict(lang="ru" if i % 2 else "en", source_id=str(i), is_test=False,
                quintile=1 + (i // 2) % 5, duplicate_group="group" + str(i),
                text="Article " + str(i), sha256=str(i))


class TestCross17(unittest.TestCase):
    def test_disjoint_reproducible_strata(self):
        old = [make(i) for i in range(60)]
        pool = [make(i) for i in range(210)]
        pool[60]["text"] = "  ARTICLE   0"
        pool[61]["duplicate_group"] = old[1]["duplicate_group"]
        pool[62]["is_test"] = True
        pool[63]["sha256"] = old[3]["sha256"]
        roles = {d["source_id"]: dict(d, role="train") for d in pool}
        roles["64"]["role"] = "internal_test"
        selected, counts = sample(pool, roles, old)
        self.assertEqual((selected, counts), sample(pool[::-1], roles, old[::-1]))
        self.assertEqual(sum(counts.values()), 145)
        self.assertEqual(len(selected), 100)
        self.assertTrue(all(int(d["source_id"]) >= 65 for d in selected))
        with self.assertRaises(ValueError):
            sample(pool[:160], roles, old)

    def test_next_in_same_stratum_no_repeat(self):
        from research_protocol.cross17_reserve import reserve
        from research_protocol.cross17 import RUN
        from generation.records import digest
        old = [make(i) for i in range(60)]
        pool = [make(i) for i in range(260)]
        roles = {d["source_id"]: dict(d, role="train") for d in pool}
        group, _ = sample(pool, roles, old)
        extra = reserve(pool[::-1], roles, group, {d["source_id"] for d in old}, {2: 1})
        en = sorted([d for d in pool[60:] if d["lang"] == "en" and d["quintile"] == 2],
                    key=lambda d: digest([RUN, "select", 42, d["source_id"]]))
        self.assertEqual(extra, [en[10]])
        self.assertNotIn(extra[0], group)

    def test_english_only_transport(self):
        group = [make(i) for i in range(100)]
        config = dict(concurrency=20, reasoning_effort="low", article_max_completion_tokens=32768)
        with patch("research_protocol.cross17_generation.frozen_ru", return_value=group[1::2]), \
                patch("research_protocol.cross17_generation.live", return_value=group[::2]) as live:
            self.assertEqual(group, generate(group, Path("mock"), config, progress=None))
            self.assertEqual(live.call_args.args[0], group[::2])
            with self.assertRaises(ValueError):
                generate(group[:-1], Path("mock"), config, progress=None)
            live.assert_called_once()
