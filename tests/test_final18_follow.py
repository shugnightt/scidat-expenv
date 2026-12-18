from unittest import TestCase
from research_protocol.final18_follow import session_counts
from research_protocol.final18_wire import flag


class TestFollow(TestCase):
    def setUp(self):
        self.ok = dict(status="complete", attempts_started=10, active_requests=0,
                       open_streams=0, peak_active_requests=20, peak_open_streams=20)

    def test_counts_include_recovered_failures(self):
        first = dict(self.ok, status="failed", attempts_started=27)
        self.assertEqual(session_counts([first, self.ok]), 37)

    def test_closed_and_unambiguous(self):
        for sessions in ([], [self.ok]*2, [dict(self.ok, status="failed")],
                         [dict(self.ok, open_streams=1)], [dict(self.ok, active_requests=2)],
                         [dict(self.ok, peak_open_streams=21)], [dict(self.ok, peak_active_requests=21)]):
            with self.assertRaises(ValueError):
                session_counts(sessions)

    def test_anomalous_brief_routes_to_inspection_only(self):
        self.assertEqual(flag("Краткое задание. Профиль.", {"blocks_status":"invalid"}),
                         ["fallback", "brief_under_25_words", "terminal_profile_marker"])
        self.assertEqual(flag("Content: " + "x "*25 + "Profile: medium", {"blocks_status":"ok"}), [])
