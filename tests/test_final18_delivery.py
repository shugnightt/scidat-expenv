from unittest import TestCase
from research_protocol import final18_delivery as d, final18_quality as q


class DeliveryChecks(TestCase):
    def setUp(self):
        self.body = "Data collection is proposed for further study. "*4
        self.src = dict(text="A scholarly article on data.", lang="en")

    def test_isolated_rule_not_an_edit(self):
        raw = self.body + "\n---\n" + self.body
        answer = dict(raw=raw, normalized=q.fold(raw), meta=dict(finish_reason="stop"))
        self.assertEqual(q.reason_en("article", answer, self.src, None), "layout_structured_layout")
        self.assertEqual(d.rule_counterfactual(answer, self.src), "technical_pass")
        self.assertEqual(answer["raw"], raw)
        with self.assertRaises(ValueError):
            q.render_en(answer)

    def test_rule_and_quote_are_separate(self):
        raw = self.body + "\n---\n> A quotation"
        answer = dict(raw=raw, normalized=q.fold(raw), meta=dict(finish_reason="stop"))
        self.assertIn("quote", d.structural(raw))
        self.assertEqual(d.rule_counterfactual(answer, self.src), "layout_structured_layout")

    def test_lexical_identity_and_order(self):
        raw = "## Methods\n**Main result** and *commentary*."
        item = dict(language="en", RAW=raw, PUBLISHED="Methods Main result and commentary.",
                    removed_ranges=[list(v) for v in q.edits(raw)])
        versions = d.progression(item)
        self.assertEqual(versions["raw"], q.fold(raw))
        self.assertEqual(versions["headings"], "Methods **Main result** and *commentary*.")
        self.assertEqual(versions["bold"], "Methods Main result and *commentary*.")
        item["removed_ranges"].pop()
        with self.assertRaises(ValueError):
            d.progression(item)
