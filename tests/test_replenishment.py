from pathlib import Path
import ast
import shutil
import tempfile
import unittest

from pipeline.io import hexdigest, read
from research_protocol.fresh_input import REFRESH, partition
from research_protocol.materialize import ROOT, ARMS, REFRESHED, prospective
from research_protocol.replenishment import roles_for
from research_protocol.preflight import input_panel
from research_protocol.render import messages_for, validate_pair


class Replenishment(unittest.TestCase):
    def test_reserved_input_panel(self):
        for mode in ("refresh-base", "refresh-colleague"):
            self.assertEqual(input_panel(mode), "refresh240-development-v1")
        for mode in ("discovery-base", "hint-absent", "extract-only", "task-extract"):
            self.assertEqual(input_panel(mode), "fresh120-discovery-v1")

    def test_isolation(self):
        panel = REFRESH.parts[0][0]
        rows = [dict(source_id=str(i),duplicate_group=str(i),text=str(i),sha256=hexdigest(str(i).encode()),
                     elibID=str(i+1),is_test=False,lang="en" if i<120 else "ru",quintile=1+i%5)
                for i in range(240)]
        _,roles = partition(rows,REFRESH)
        self.assertEqual(roles_for(rows,panel,roles),roles)
        for key,v in (("text","xx"),("duplicate_group","5"),("lang","ru"),("is_test",True)):
            with self.assertRaises(ValueError):
                roles_for([dict(rows[0],**{key:v}),*rows[1:]],panel,roles)

    def test_unchanged_writer(self):
        old = {}
        for mode in ("discovery-base",*REFRESHED):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for k in ("generation","prompts","pipeline"):
                    (root/k).mkdir()
                for path in ("generation/defaults.json","generation/protocol.py","generation/screening.py",
                             "generation/runner.py","pipeline/iteration.py"):
                    shutil.copyfile(ROOT/path,root/path)
                prospective(root,mode)
                pair = read(root/"prompts/pair.json")
                self.assertEqual(pair["id"],"scidat-"+ARMS[mode])
                validate_pair(pair)
                for f in root.rglob("*.py"):
                    ast.parse(f.read_text(encoding="utf-8"))
                runner = (root/"generation/runner.py").read_text(encoding="utf-8")
                self.assertIn("refresh240-v1" if mode in REFRESHED else "fresh600-v1",runner)
                self.assertNotIn("reuse(job,",runner)
                for lang in ("ru","en"):
                    s = dict(lang=lang,text="UNSEEN DOCUMENT")
                    writer = messages_for(pair["article"],"article",s,"BRIEF")
                    first = messages_for(pair["summary"],"summary",s,None)
                    if mode=="discovery-base":
                        old[lang] = writer,first
                    self.assertNotIn(s["text"],writer[1]["content"])
                    self.assertEqual(writer,old[lang][0])
                    self.assertEqual(first==old[lang][1],mode!="refresh-colleague")
