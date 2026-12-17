import unittest

from research_protocol.replay_checkpoint import check_stages
from research_protocol.replay_queue import launch


class CheckpointTest(unittest.TestCase):
    def test_exact_stop(self):
        order = ["v19", "v54", *map(str, range(21)), "v45", "v06", "v46", *map(str, range(21, 45))]
        stages = dict.fromkeys(order[:25], "complete")
        stages.update(v19="incomplete", v54="partial_coverage", v45="auditing", v06="running")
        check_stages(order, stages)
        for changes in (dict(v45="complete"), dict(v06="stopped"), dict(v46="running"),
                        dict(v54="auditing"), dict(v19="complete"), {"1": "running"}):
            with self.assertRaises(ValueError):
                check_stages(order, {**stages, **changes})
        with self.assertRaises(ValueError):
            check_stages(order[:-1] + ["v45"], stages)

    def test_no_injected_takeover(self):
        from pathlib import Path
        with self.assertRaises(ValueError):
            launch(Path("."), resume_v3=True)
        with self.assertRaises(ValueError):
            launch(Path("."), resume_v3=True, recovery=True, takeover=object())
