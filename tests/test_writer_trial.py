from copy import deepcopy
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

from pipeline.io import read
from research_protocol.materialize import MODULE, SPECIALIST, specialist
from research_protocol.replication import PILOT
from research_protocol.writer_trial import expected_form, valid_writer, writer_change


class WriterTrialTest(unittest.TestCase):
    def fixture(self, writer):
        base = read(MODULE/"commission.json")
        delivery = read(MODULE/"delivery.json")
        systems = read(MODULE/"specialist.json")
        if writer != PILOT:
            base["summary"] = read(MODULE/"evidence.json")
        current = deepcopy(base)
        current.update(delivery=delivery, parent_writer=writer)
        for lang in systems:
            if writer != PILOT:
                base["article"][lang]["text"] += "\n\n"+delivery[lang]
            current["article"][lang]["text"] += "\n\n"+delivery[lang]
            current["article"][lang]["system"] = systems[lang]
        return base, current

    def test_only_system_change(self):
        for writer in SPECIALIST.values():
            old, new = self.fixture(writer)
            self.assertTrue(valid_writer(new, old))
            for lang in ("ru", "en"):
                src = dict(lang=lang, text="hidden full human document")
                cfg = dict(model="test")
                payload = expected_form(cfg, new["article"], src, "field notes")
                self.assertNotIn(src["text"], str(payload))
                self.assertIn("field notes", str(payload))
                prior = deepcopy(payload)
                prior["messages"][0]["content"] = old["article"][lang]["system"]
                writer_change(prior, payload, lang)
                for key in ("seed", "messages", "reasoning_effort"):
                    with self.assertRaises(ValueError):
                        writer_change(prior, dict(payload, **{key:None}), lang)
            new["article"]["ru"]["text"] += " "
            self.assertFalse(valid_writer(new, old))
            old, new = self.fixture(writer)
            new["article"]["en"]["text"] = read(MODULE/"commission.json")["article"]["en"]["text"]
            self.assertFalse(valid_writer(new, old))

    def test_inheritance_modules_compile(self):
        import shutil
        for mode, parent in SPECIALIST.items():
            with tempfile.TemporaryDirectory() as d:
                out = Path(d)
                for name in ("generation", "pipeline", "prompts", "research_protocol", "transforms", "measurement"):
                    shutil.copytree(MODULE.parent/name, out/name, ignore=shutil.ignore_patterns("__pycache__"))
                shutil.copyfile(MODULE.parent/"run.py", out/"run.py")
                specialist(out, mode)
                for name in ("generation/study_inherit.py", "generation/protocol.py",
                             "generation/runner.py", "pipeline/iteration.py"):
                    compile((out/name).read_text(encoding="utf-8"), name, "exec")
                current = read(out/"prompts/pair.json")
                self.assertTrue(valid_writer(current, self.fixture(parent)[0]))
                subprocess.run(
                    [sys.executable, "-B", "-c",
                     "import sys; sys.path.append(sys.argv[1]); import research_protocol.preflight", str(MODULE.parent)],
                    cwd=out, check=True)
