import unittest

from pipeline.io import hexdigest, read
from research_protocol.fresh_input import partition, PANELS
from research_protocol.prospective import MODULE, outcome, screen, roles_for
from research_protocol.render import validate_pair


class ProspectiveTest(unittest.TestCase):
    def test_isolated_content_clause(self):
        baseline = read(MODULE/"commission.json")
        for variant in ("materials.json","task_only.json"):
            spec = read(MODULE/variant)
            validate_pair(dict(baseline,summary=spec))
            for lang, mark in [("en","Content: "),("ru","Содержание: ")]:
                plain = baseline["summary"][lang]
                self.assertEqual(plain["system"],spec[lang]["system"])
                def parts(txt):
                    pre, item = txt.split(mark)
                    clause, post = item.split("\n\n",1)
                    return pre,clause,post
                head, body, foot = parts(plain["text"])
                prefix, treatment, suffix = parts(spec[lang]["text"])
                self.assertEqual((head,foot),(prefix,suffix))
                self.assertNotEqual(body,treatment)
                self.assertEqual(treatment.startswith(body+" "), variant=="materials.json")

    def test_registration(self):
        docs = []
        for lang in ("ru","en"):
            for q in range(1,6):
                for i in range(60):
                    sid = str(len(docs))
                    docs.append(dict(lang=lang, quintile=q, text=sid, sha256=hexdigest(sid.encode()),
                                     source_id=sid, duplicate_group=sid, is_test=False, elibID=None))
        panels, roles = partition(docs)
        for panel, n in zip(PANELS,(120,480),strict=True):
            rows = panels[panel]
            self.assertEqual(len(roles_for(rows, panel, roles)), n)
            self.assertEqual(len(roles_for(rows[::-1], panel, roles)), n)
            for change in (dict(duplicate_group="other"),dict(text="different"),dict(is_test=True)):
                with self.assertRaises(ValueError):
                    roles_for([dict(rows[0], **change)] + rows[1:], panel, roles)
            with self.assertRaises(ValueError):
                roles_for(rows[1:] + rows[1:2], panel, roles)

    def test_legacy_admission(self):
        h = "abcd " * 60
        self.assertIsNone(screen(h, "**Content**: ideas **Profile:** prose")["reason"])
        self.assertEqual(screen(h, "Content: short")["admission"], "entire_request_within_cap")
        self.assertEqual(screen(h, "")["reason"], "summary_blocks_invalid")
        self.assertIsNotNone(screen(h, "Content: " + h + " Profile: other")["reason"])

    def test_transport_and_text(self):
        def answer(text, stop):
            return dict(normalized=text, meta=dict(finish_reason=stop))
        self.assertEqual(outcome("article", answer("", "stop")), "article_empty")
        self.assertEqual(outcome("article", answer("content","length")), "article_length_limit_partial")
        self.assertEqual(outcome("summary", answer("","length")), "summary_length_limit_no_text")
        self.assertIsNone(outcome("article", answer("content","stop")))
