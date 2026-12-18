from unittest import TestCase
from research_protocol.final18_primary import rescue


class CommonTriple(TestCase):
    def setUp(self):
        self.item = dict(usable=False, tts=7.8, shuffle=0., perturbation=.02,
                         mle=None, missing=["mle"])

    def test_only_diagnostics(self):
        promoted = rescue(self.item)
        self.assertTrue(promoted["usable"])
        self.assertEqual(promoted["auxiliary_missing"], ["mle"])
        self.assertFalse(self.item["usable"])
        self.assertEqual(rescue(promoted), promoted)

    def test_broken_observation_stays_out(self):
        for reason in ("shuffle", "perturbation", "windows", "incomplete", "tts"):
            v = dict(self.item, missing=["mle", reason])
            self.assertFalse(rescue(v)["usable"])

    def test_inconsistent_status_is_not_trusted(self):
        with self.assertRaises(ValueError):
            rescue(dict(self.item, shuffle=None))
        with self.assertRaises(ValueError):
            rescue(dict(self.item, usable=True))
