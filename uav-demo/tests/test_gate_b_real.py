"""Opt-in check of the REAL Gate B (CLIP weights + the team's semantic_gate.pt).  Skipped unless you point it at the file:

    GATE_B_CKPT=/path/to/semantic_gate.pt python -m pytest tests/test_gate_b_real.py -q

It needs torch + open_clip_torch and, the first time, internet for the CLIP weights (~350 MB).
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CKPT = os.environ.get("GATE_B_CKPT")


def _have_clip():
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(CKPT and Path(CKPT).is_file() and _have_clip(), "set GATE_B_CKPT and install torch + open_clip_torch")
class RealGateBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from server.detectors import SemanticGate
        cls.gate = SemanticGate(Path(CKPT), ["maritime", "urban", "vegetation"], "cpu")

    def prep(self, color, size=(640, 480)):
        import io
        from server.imaging import decode_image
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, "JPEG")
        return decode_image(buf.getvalue(), "x.jpg")

    def test_the_clip_build_matches_the_one_the_gate_was_trained_with(self):
        # the checkpoint stores its text embeddings: re-embedding its prompts must reproduce them
        self.assertIsNone(self.gate.warning, self.gate.warning)
        self.assertGreater(self.gate.text_cos, 0.999)

    def test_answer_is_a_valid_distribution_with_both_votes(self):
        out = self.gate.infer(self.prep((20, 90, 160)))
        for k in ("probs", "probe", "zeroshot"):
            self.assertEqual(out[k].shape, (3,))
            self.assertAlmostEqual(float(out[k].sum()), 1.0, places=5)
        self.assertIsInstance(out["unsure"], bool)

    def test_the_answer_does_not_depend_on_image_size_beyond_the_320px_copy(self):
        a = self.gate.infer(self.prep((30, 120, 40), (2000, 1500)))["probs"]
        b = self.gate.infer(self.prep((30, 120, 40), (800, 600)))["probs"]
        np.testing.assert_allclose(a, b, atol=0.02)


if __name__ == "__main__":
    unittest.main()
