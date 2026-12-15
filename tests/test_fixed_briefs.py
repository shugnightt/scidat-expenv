import ast
from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
import unittest

from pipeline.io import read
from research_protocol.assignment import FIXED, proposal, valid_writer, PARENT
from research_protocol.fixed_briefs import compare_writer
from research_protocol.materialize import ROOT, ARMS, fixed_writer
from research_protocol.render import messages_for, validate_pair


class FixedTrial(unittest.TestCase):
    def parent(self):
        return dict(proposal("writer-repeat"),id="scidat-"+PARENT)

    def test_combinations(self):
        self.assertEqual(len({t[1:] for t in FIXED.values()}),4)
        control = self.parent()
        for mode,(name,hint,link) in FIXED.items():
            pair = proposal(mode)
            self.assertTrue(valid_writer(pair,control))
            self.assertEqual(name,ARMS[mode])
            validate_pair(pair)
            for lang in ("ru","en"):
                x = dict(lang=lang,text="UNSENT "*491)
                note = "A label: 491. {words}."
                def request(p):
                    return dict(seed=42,messages=messages_for(p["article"],"article",x,note))
                orig,new = request(control), request(pair)
                compare_writer(mode,lang,note,orig,new)
                self.assertEqual(request(pair)==orig,mode=="writer-repeat")
                self.assertNotIn("UNSENT",new["messages"][1]["content"])
                self.assertEqual(new["messages"][1]["content"].count("491"),1+int(hint))
                self.assertEqual(new["messages"][0]==orig["messages"][0],not link)
                with self.assertRaises(ValueError):
                    compare_writer(mode,lang,note,orig,dict(new,seed=41))

    def test_drift(self):
        parent = self.parent()
        for mode in FIXED:
            pair = proposal(mode)
            with self.assertRaises(ValueError):
                validate_pair(dict(pair,word_hint=not pair["word_hint"]))
            changed = deepcopy(pair)
            changed["article"]["ru"]["text"] += " Extra"
            self.assertFalse(valid_writer(changed,parent))
            self.assertFalse(valid_writer(pair,dict(parent,summary={})))

    def test_materialized_scripts(self):
        for mode in FIXED:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for k in ("generation","prompts","pipeline"):
                    (root/k).mkdir()
                for path in ("generation/defaults.json","generation/protocol.py","generation/screening.py",
                             "generation/runner.py","pipeline/iteration.py"):
                    shutil.copyfile(ROOT/path,root/path)
                fixed_writer(root,mode)
                pair = read(root/"prompts/pair.json")
                self.assertEqual(pair,proposal(mode))
                for f in root.rglob("*.py"):
                    ast.parse(f.read_text(encoding="utf-8"))
                inherited = (root/"generation/study_inherit.py").read_text(encoding="utf-8")
                self.assertIn('STRICT = "'+PARENT+'"',inherited)
                self.assertIn("and valid_writer(",inherited)
                self.assertIn('base_generation = cfg["generation"]',inherited)
                runner = (root/"generation/runner.py").read_text(encoding="utf-8")
                self.assertIn("from .study_screening import summary_length_screening",runner)
                self.assertEqual((root/"generation/screening.py").read_bytes(),
                                 (ROOT/"generation/screening.py").read_bytes())
                from runpy import run_path
                from research_protocol.prospective import screen
                live = run_path(str(root/"generation/study_screening.py"))["summary_length_screening"]
                h = "source text " * 22
                for note in ("**Content**: missing profile", "**Содержание:** часть **Профиль:** текст",
                             "Content: first Profile: overview", "**Content**: " + h):
                    self.assertEqual(screen(h,note),live(h,note))
                note = "**Content**: missing profile"
                self.assertEqual(screen(h,note)["content_upper_bound"],len(note))
                self.assertIn("reuse(job, self.out)",runner)
                self.assertIn('digest(["fresh600-v1", x])',runner)
                step = (root/"pipeline/iteration.py").read_text(encoding="utf-8")
                self.assertIn("previous=resolve_previous(",step)
                self.assertIn("with guard,",step)
