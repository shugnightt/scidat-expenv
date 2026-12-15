from collections import Counter
import unittest

from research_protocol.expanded_panel import assignment, bind, METHOD, ROLES


def artificial():
    grouped = {str(i):dict(intake="old" if i<36 else "new",group=str(i),lang="ru" if i%2 else "en",
                           role=ROLES[i%3],quintile=1) for i in range(83)}
    slot = {k:{i:[dict(source_id=i,lang=r["lang"],group=i,label=j,quintile=1,
                       text=(k if j else "H")+i) for j in (0,1)] for i,r in grouped.items()} for k in METHOD}
    return grouped,slot


class Expanded(unittest.TestCase):
    def test_equal_counts_and_unchanged_split(self):
        groups,slot = artificial()
        inputs,plan = bind(groups,slot)
        c = plan["choices"]
        self.assertEqual(c,assignment(dict(reversed(list(groups.items())))))
        for role in ROLES:
            ids = plan["roles"][role]
            for arm,x in inputs.items():
                human = x[role][::2]
                machine = x[role][1::2]
                self.assertEqual([r["group"] for r in human],ids)
                self.assertEqual([r["group"] for r in machine],ids)
                for r in machine:
                    i = r["group"]
                    self.assertEqual(r["text"],(c[i] if arm=="mixed" else arm)+i)
            for batch in ("old","new"):
                for lang in ("ru","en"):
                    mix = Counter(c[i] for i in ids if groups[i]["lang"]==lang and groups[i]["intake"]==batch)
                    self.assertLessEqual(abs(mix["brief"]-mix["outline"]),1)

    def test_reject_misaligned_labels(self):
        groups,slot = artificial()
        slot["outline"]["31"][1]["label"] = 0
        with self.assertRaises(ValueError):
            bind(groups,slot)

    def test_reject_changed_human(self):
        groups,slot = artificial()
        slot["brief"]["9"][0]["text"] = "other"
        with self.assertRaises(ValueError):
            bind(groups,slot)

    def test_reject_repeated_group(self):
        groups,slot = artificial()
        groups["4"]["group"] = "3"
        with self.assertRaises(ValueError):
            bind(groups,slot)
