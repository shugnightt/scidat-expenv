"""Verify the additional checks bracketing the original two-release cache."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from pipeline.io import canonical, hexdigest, read, save
from research_protocol import replay_reuse as rr


class ReuseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.result = self.root / "current"
        self.receipt = self.result / "provenance/source-comparison.json"
        self.module = SimpleNamespace(BASE="anchor", CHECK="other", verified_previous=Mock())
        env = patch.dict(rr.os.environ, SCIDAT_PARENT_WORKSPACE=str(self.root / "lab"))
        mods = patch.dict("sys.modules", {"research_protocol.study_sources":self.module})
        env.start()
        self.addCleanup(env.stop)
        mods.start()
        self.addCleanup(mods.stop)

    def test_guard(self):
        self.assertIsNone(rr.previous_for_sources(self.result, None, False))
        self.assertFalse(read(self.receipt)["use_cache"])
        for name in ("anchor", "other"):
            save(self.root / "checks" / (name+"-delivery.json"), {})
        data = [dict(article_sha256=str(i)) for i in range(80)]
        save(self.root / "lab/runs/other/result/cohort.json", data)
        save(self.result / "cohort.json", data)
        self.assertIsNone(rr.previous_for_sources(self.result, None, False))
        self.assertEqual(read(self.receipt)["reason"], "identical_generated_text")
        self.module.verified_previous.assert_not_called()
        save(self.result / "cohort.json", [dict(article_sha256="g"+str(i)) for i in range(80)])
        rr.previous_for_sources(self.result, None, False)
        self.module.verified_previous.assert_called_once_with(self.result, None, False)

    def test_human_must_match_twice(self):
        data = [dict(source_id=str(i), origin="human", tts=i) for i in range(80)]
        signatures = {r["source_id"]:hexdigest(canonical(r)) for r in data}
        save(self.receipt, dict(use_cache=True, signatures=dict(anchor=signatures, other=signatures),
                                differences=[]))
        rr.verify_human(self.result, data + [dict(origin="generated")])
        data[1]["tts"] += .001
        with self.assertRaises(ValueError):
            rr.verify_human(self.result, data)
