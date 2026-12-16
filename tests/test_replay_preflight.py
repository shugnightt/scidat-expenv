import json
from pathlib import Path
import tempfile
import unittest

from generation.records import digest, write_record
from pipeline.io import hexdigest
from research_protocol import replay_preflight as check


SOURCE = "Marker and filter respond to signals in laboratory observations. " * 18
NOTES = "**Content** Marker signal and filter observed.\n**Profile:** Brief."


def write_journal(root, entries):
    sid = "synthetic"
    path = root / "documents" / hexdigest(sid.encode()) / "summary"
    key = digest(dict(snapshot_sha256="fixture", source_id=sid, stage="summary", request_sha256=digest({})))
    write_record(path / "request.json", dict(stage="summary", payload={}, source_id=sid, stage_sha256=key))
    for i, (state, raw) in enumerate(entries, 1):
        record = dict(stage_sha256=key, state=state, attempt=i)
        if raw:
            record["response"] = dict(raw=raw, normalized=" ".join(raw.split()),
                                      meta=dict(finish_reason="stop", status="complete"))
        if state == "rejected":
            record["reason"] = "summary_ambiguous_fields"
        write_record(path / f"attempt-{i:06d}.json", record)
    return [dict(source_id=sid, text=SOURCE, lang="en")]


class PreflightTests(unittest.TestCase):
    def test_strict_extract_limits(self):
        self.assertEqual(check.candidates(SOURCE, "en"), (True, True))
        self.assertEqual(check.candidates("They monitor daily flow using three sensors. " * 25, "en"),
                         (True, False))
        self.assertEqual(check.candidates("Marker. Filter. " * 40, "en"), (False, False))
        self.assertEqual(check.candidates(" ".join(["Sensor"] * 44 + ["records."]) * 5, "en"),
                         (True, False))
        self.assertEqual(check.candidates("Датчик измеряет параметры потока в контрольном сечении. " * 20,
                                          "ru"), (True, True))

    def test_repeated_answers_count_one_source_and_skip_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = write_journal(root, [("failed", ""), ("rejected", "Content: missing"),
                                           ("rejected", NOTES), ("rejected", NOTES)])
            sources.append(dict(source_id="untouched", text="Тест. " * 60, lang="ru"))
            before = {p: p.read_bytes() for p in root.rglob("*.json")}
            result = check.inspect(sources, root, "fixture")
            self.assertEqual(result["structural"]["v26_no_candidate"], dict(ru=1, en=0, all=1))
            self.assertEqual(result["revised_answers"]["ok"], 2)
            self.assertEqual(result["first_valid_answer"], {2: 1})
            self.assertEqual(result["documents"]["answers"], 3)
            self.assertEqual(result["documents"]["newly_valid"], 1)
            self.assertNotIn("Marker", json.dumps(result))
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*.json")})
            with self.assertRaises(ValueError):
                check.inspect(sources, root, "different")

    def test_original_and_length_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = write_journal(root, [("rejected", NOTES + SOURCE),
                                           ("succeeded", "Content: Marker and filter. Profile: Brief.")])
            result = check.inspect(sources, root, "fixture")
            self.assertEqual(result["revised_answers"], {"brief_over_half": 1, "ok": 1})
            self.assertEqual(result["documents"]["original_valid"], 1)
            self.assertEqual(result["documents"]["lost_valid"], 0)
