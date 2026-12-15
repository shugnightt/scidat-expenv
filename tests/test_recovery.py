import unittest

from research_protocol.recovery import check_sessions


class RestartTest(unittest.TestCase):
    def setUp(self):
        def stamp(minute):
            return f"2026-01-01T10:{minute:02d}:00+00:00"

        self.first = dict(session_id="a", status="running", documents_done=119, documents_total=120,
                          attempts_started=227, active_requests=1, open_streams=0, peak_active_requests=20,
                          started_at=stamp(0), updated_at=stamp(19))
        self.second = dict(self.first, session_id="b", status="complete", documents_done=120,
                           attempts_started=1, active_requests=0, peak_active_requests=1,
                           started_at=stamp(21), updated_at=stamp(23))
        self.pending = dict(session_id="a", started_at=stamp(9))
        self.before = dict(self.first, updated_at=stamp(18))
        self.ended = stamp(20)

    def verify(self, *sessions):
        return check_sessions(self.before, sessions, self.pending, self.ended, 227)

    def test_exact_restart(self):
        self.assertEqual(self.verify(self.second, self.first), self.second)

    def test_reject_replacement_or_overlap(self):
        for change in (dict(session_id="a"), dict(started_at=self.ended), dict(status="running"),
                       dict(active_requests=1), dict(open_streams=1), dict(attempts_started=2),
                       dict(documents_done=119)):
            with self.assertRaises(ValueError):
                self.verify(self.first, dict(self.second, **change))
        with self.assertRaises(ValueError):
            self.verify(self.first, self.second, self.second)

    def test_reject_unknown_activity(self):
        for change in (dict(peak_active_requests=21), dict(active_requests=2),
                       dict(open_streams=1), dict(session_id="other"), dict(attempts_started=228)):
            with self.assertRaises(ValueError):
                self.verify(dict(self.first, **change), self.second)
