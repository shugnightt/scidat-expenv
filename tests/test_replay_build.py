"""Network-free RU/EN delivery and resume through each isolated scheduler."""
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from research_protocol.replay_build import ROOT, configure
from research_protocol.replay_catalog import pair_for, series
from research_protocol.replay_context import _NEED
from research_protocol.replay_middle import REVISED
if __package__:
    from .test_replay_middle import fixture
    from .test_replay_retry import Script
else:
    from test_replay_middle import fixture
    from test_replay_retry import Script


class InstalledTest(unittest.TestCase):
    def test_inventory(self):
        arms, aliases, combinations = series()
        self.assertEqual(len(arms), 49)
        self.assertEqual(aliases["v33"], "v42")
        self.assertEqual(arms["v53"]["article"], arms["v02"]["article"])
        labels = set(arms) | set(aliases) | set(combinations) | {"v37"}
        self.assertFalse({f"v{i:02}" for i in range(1, 60)} - labels)

    def test_render_and_replay(self):
        for key in (*series()[0], *REVISED):
            if key in _NEED:  # Parent-dependent inputs have separate fixture tests.
                continue
            with self.subTest(key=key), tempfile.TemporaryDirectory() as temp:
                self.exercise(key, Path(temp))

    def exercise(self, key, checkout):
        gen = checkout / "generation"
        shutil.copytree(ROOT / "generation", gen, ignore=shutil.ignore_patterns("__pycache__", "test_*"))
        for path in ("prompts/pair.json", "pipeline/iteration.py", "pipeline/segment_source.py",
                     "transforms/dictionaries.py"):
            (checkout / path).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / path, checkout / path)
        pair = pair_for(key)
        configure(checkout, pair)
        name = "replay_test_" + uuid4().hex
        spec = spec_from_file_location(name, gen / "__init__.py")
        mod = module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
            runner = import_module(name + ".runner")
            for lang in ("ru", "en"):
                h, s = fixture(lang)
                if key in REVISED:
                    for label in ("Содержание", "Профиль", "Content", "Profile"):
                        s = s.replace(label + ":", "**" + label + "**")
                source = dict(lang=lang, text=h, source_id="example")
                replies = [s] if pair["kind"] == "summary" else []
                if key == "v57":
                    replies.append("Opening.")
                script = Script(replies + ["## Title\nBody.", "Plain body."])
                config = dict(retry_initial_seconds=.001, retry_max_seconds=.002)
                with patch.object(runner, "Synthetic", return_value=script):
                    for i in range(2):
                        rows = runner.generate([source], checkout / lang, config,
                                               synthetic=True, progress=lambda *a, **k: None)
                        self.assertEqual(rows[0]["status"], "ok")
                self.assertFalse(script.replies)
                self.assertEqual(script.calls[-1], script.calls[-2])
                self.assertEqual(script.calls[0][1]["reasoning_effort"], pair["first"])
                self.assertIn(h, script.calls[0][1]["messages"][-1]["content"])
                body = script.calls[-1][1]
                self.assertEqual(body["reasoning_effort"], pair["writer"])
                self.assertEqual(body["max_completion_tokens"], 65536)
                for k in ("top_p", "temperature"):
                    self.assertEqual(body.get(k), pair.get(k))
        finally:
            for n in list(sys.modules):
                if n == name or n.startswith(name + "."):
                    del sys.modules[n]
