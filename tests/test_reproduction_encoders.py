import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from measurement.encoders import model_directory
from research_reproduction.encoders import encoder_manifest, open_encoder


class EncoderTests(unittest.TestCase):
    def test_native_coverage_and_pooling(self):
        opts = {"context_length": 12, "context_margin": 2}
        text = "первое " + " ".join(f"w{i}" for i in range(25)) + " final"
        with open_encoder("token", opts, synthetic=True) as token:
            points, coverage = token.tokens(text)
            self.assertEqual(points.shape, (27, 12))
            self.assertEqual(coverage["tokens_covered"], 27)
            self.assertTrue(coverage["synthetic"])
            self.assertGreater(len(coverage["blocks"]), 1)
            owned = [i for _, _, start, stop in coverage["blocks"] for i in range(start, stop)]
            self.assertEqual(owned, list(range(27)))
            with self.assertRaises(ValueError):
                token.document(text)
        # Both test-double roles use identical features. Pooling must count
        # every content token once even at overlaps and an abbreviated last step.
        with open_encoder("text", opts, synthetic=True) as document:
            vec, meta = document.document(text)
            np.testing.assert_array_equal(vec, points.mean(axis=0, dtype=np.float64))
            self.assertEqual(meta["input_sha256"], coverage["input_sha256"])
            with self.assertRaisesRegex(ValueError, "undefined"):
                document.document("")

    def test_known_options_and_manifest(self):
        manifest = encoder_manifest({"device": "cpu"}, synthetic=True)
        self.assertEqual(manifest["backend"], "synthetic-fixture")
        self.assertIsNone(manifest["assets"])
        self.assertEqual(manifest["settings"]["context_length"], 512)
        self.assertIn("numpy", manifest["execution"]["packages"])
        for bad in ({"context_length": 1000}, {"unknown": 3}, {"context_length": 12, "context_margin": 5}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                encoder_manifest(bad, synthetic=True)

    def test_corrupt_cached_asset_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "config.json")
            path.write_bytes(b"corrupt")
            spec = {"repository": "test/model", "revision": "test", "files": {"config.json": "0"*64}}
            with patch("huggingface_hub.hf_hub_download", return_value=str(path)) as get:
                with self.assertRaisesRegex(ValueError, "checksum"):
                    model_directory(spec, offline=True, cache_dir=tmp)
                self.assertEqual(get.call_args.kwargs["cache_dir"], tmp)
                self.assertTrue(get.call_args.kwargs["local_files_only"])

    @unittest.skipUnless(os.environ.get("SCIDAT_TEST_LIVE_ENCODERS") == "1", "requires both pinned model caches")
    def test_offline_models_match_direct_forward(self):
        import torch

        text = "The sample covers two sentences. Здесь есть второй язык."
        for role, size in (("token", 768), ("text", 1024)):
            with self.subTest(role=role), open_encoder(role, {"device": "cpu"}) as encoder:
                encode = encoder.tokens if role == "token" else encoder.document
                first, meta = encode(text)
                second, _ = encode(text)
                np.testing.assert_array_equal(first, second)
                self.assertFalse(meta["synthetic"])
                self.assertEqual(meta["tokens_covered"], meta["n_tokens"])
                self.assertEqual(first.shape[-1], size)
                tokenizer = encoder.model.tok
                native = tokenizer(text, return_tensors="pt", return_special_tokens_mask=True)
                mask = native.pop("special_tokens_mask")[0].bool()
                with torch.inference_mode():
                    expected = encoder.model.model(**native).last_hidden_state[0][~mask].numpy()
                if role == "text":
                    expected = expected.mean(axis=0, dtype=np.float64)
                np.testing.assert_allclose(first, expected, rtol=1e-6, atol=1e-6)
