from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research_protocol import extract_coverage as coverage


class DirectRead(unittest.TestCase):
    def test_require_proof_of_same_parent_and_complete_roster(self):
        parent = SimpleNamespace(run_id=coverage.DIRECT, lineage={"archive_sha256":"a"})
        docs = [dict(parent_run_id=parent.run_id)]*240
        self.assertIs(coverage.resolved(parent,(parent.lineage,docs)), docs)
        for proof in (({},docs), (parent.lineage,docs[:-1]),
                      (parent.lineage,docs[:-1]+[dict(parent_run_id='other')])):
            with self.assertRaises(ValueError):
                coverage.resolved(parent,proof)

    def test_two_stage_always_uses_generic_verification(self):
        for name in (coverage.BASE,coverage.FIRST,coverage.INHERIT):
            parent = SimpleNamespace(run_id=name)
            with patch.object(coverage,'documents',return_value='r') as base:
                self.assertEqual(coverage.resolved(parent,None),'r')
                base.assert_called_once_with(parent)
