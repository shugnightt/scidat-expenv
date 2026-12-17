import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from pipeline.io import save
from research_protocol import supplementary_prepare as prep
from research_reproduction import experiment


class PreparationTests(unittest.TestCase):
    def test_pan_source_and_model_balance(self):
        rows = [dict(id=f"{i}-{j}", source_group_id=str(i),
                     generator=f"m{j}" if j else "human", label="machine" if j else "human",
                     text=f"row {i} {j}") for i in range(1087) for j in range(14)]
        a = prep.pan_groups(rows, 42, 500, {})
        self.assertEqual(a, prep.pan_groups(reversed(rows), 42, 500, {}))
        self.assertNotEqual(a, prep.pan_groups(rows, 20261213, 500, {}))
        self.assertEqual(Counter(Counter(r["source_group_id"] for r in a).values()), {2: 500})
        n = Counter(r["generator"] for r in a if r["label"] == "machine")
        self.assertEqual(Counter(n.values()), {38: 7, 39: 6})
        a[1]["text"] = "  "
        audit = {}
        b = prep.pan_groups(rows, 42, 500, audit)
        self.assertEqual(audit["skipped_empty_at_draw"], 1)
        self.assertEqual(Counter(r["generator"] for r in b if r["label"] == "machine"), n)
        self.assertTrue(all(r["text"].strip() for r in b))
        with self.assertRaises(ValueError):
            prep.pan_groups(rows[:-1], 42, 500, {})

    def test_atomic_freeze_provenance_overlap_and_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "reference"
            cfg = experiment.effective_config(experiment.PACKAGE / "protocol.json", ["gpt2"], "research", "live")
            save(ref / "config.json", cfg)
            save(ref / "code.json", {"config_sha256": prep.digest(cfg)})
            path = root / "sources/mgtbench/synthetic"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"fixture")
            rows = [dict(id=str(i), source_group_id=str(i // 2), text=f"example {i}", language="en",
                         label="machine" if i % 2 else "human", split="unspecified") for i in range(1200)]
            with patch.object(prep.source, "records", return_value=rows):
                a, b = [prep.freeze(root, ref, "mgtbench", seed) for seed in prep.SEEDS]
                self.assertEqual(prep.freeze(root, ref, "mgtbench", 42), a)
                self.assertEqual(len(a["documents"]), 1000)
                self.assertNotEqual(a["sample_sha256"], b["sample_sha256"])
                self.assertEqual(a["source_sha256"], b["source_sha256"])
                self.assertFalse(a["source"]["eligible_for_official_thresholds"])
                self.assertEqual(a["statistics"]["selection_scope"], prep.SCOPE)
                self.assertTrue(all(d["split"] == "unspecified" and "text" not in d for d in a["documents"]))
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    prep.freeze(root, ref, "mgtbench", 42)
                with self.assertRaises(ValueError):
                    prep.freeze(root, ref, "mgtbench", 1)
