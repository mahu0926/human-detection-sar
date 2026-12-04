"""MoE + SAHI runs each routed expert plain or with SAHI (models.yaml `expert_mode`, the team repo's `experts.mode`
in configs/moe_mixed_sahi.yaml: maritime plain, urban plain, vegetation SAHI).  Synthetic mode: no torch needed."""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def jpeg_bytes(w=2000, h=1500):
    rng = np.random.default_rng(0)
    arr = (rng.normal(110, 30, (h // 10, w // 10, 3)).clip(0, 255)).astype(np.uint8).repeat(10, 0).repeat(10, 1)
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "JPEG"); return buf.getvalue()


def patched_config(old, new):
    from server.config import load_config
    text = (ROOT / "models.yaml").read_text()
    assert old in text, old
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.yaml"; p.write_text(text.replace(old, new, 1))
        return load_config(p)


class ConfigTests(unittest.TestCase):
    def test_shipped_config_is_the_mixed_variant(self):
        from server.config import load_config
        m = {x.id: x for x in load_config().models}
        self.assertEqual(m["moe_sahi"].expert_mode, {"maritime": "plain", "urban": "plain", "vegetation": "sahi"})
        self.assertEqual(m["moe"].expert_mode, {})                      # the plain MoE panel has no modes

    def test_a_terrain_left_out_runs_sahi(self):
        c = patched_config("expert_mode: {maritime: plain, urban: plain, vegetation: sahi}", "expert_mode: {maritime: plain}")
        self.assertEqual({x.id: x for x in c.models}["moe_sahi"].expert_mode, {"maritime": "plain"})

    def test_an_older_models_yaml_without_expert_mode_keeps_sahi_everywhere(self):
        c = patched_config("    expert_mode: {maritime: plain, urban: plain, vegetation: sahi}\n", "")
        self.assertEqual({x.id: x for x in c.models}["moe_sahi"].expert_mode, {})

    def test_bad_values_and_unknown_terrains_are_rejected(self):
        with self.assertRaises(ValueError):
            patched_config("urban: plain, vegetation: sahi}", "urban: plain, vegetation: tiles}")
        with self.assertRaises(ValueError):
            patched_config("expert_mode: {maritime: plain,", "expert_mode: {forest: plain, maritime: plain,")


class StubGate:
    synthetic = True
    def __init__(self, probs): self.probs = np.array(probs)
    def infer(self, prep): return {"probs": self.probs, "unsure": None}


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["CKP_DIR"] = cls.tmp.name; os.environ["LABELS_DIRS"] = cls.tmp.name
        from server.config import load_config
        from server.imaging import decode_image
        from server.registry import Registry
        cls.reg = Registry(load_config())
        cls.prep = decode_image(jpeg_bytes(), "t.jpg")

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CKP_DIR", None); os.environ.pop("LABELS_DIRS", None); cls.tmp.cleanup()

    def sahi(self, route):
        return self.reg.run(self.prep, group="ablation", only=["moe_sahi"], route=route)["results"][0]

    def moe(self, route):
        return self.reg.run(self.prep, group="main", only=["moe"], route=route)["results"][0]

    def test_maritime_and_urban_run_plain_without_tiles(self):
        for t in ("maritime", "urban"):
            r = self.sahi(t)
            self.assertEqual([(e["terrain"], e["mode"]) for e in r["moe"]["experts"]], [(t, "plain")])
            self.assertEqual((r["sahi"]["n_tiles"], r["sahi"]["tiles"]), (0, []))

    def test_vegetation_runs_sahi_with_the_tile_trained_file(self):
        r = self.sahi("vegetation")
        self.assertEqual([(e["terrain"], e["file"], e["mode"]) for e in r["moe"]["experts"]],
                         [("vegetation", "expert_vegetation_tile.pt", "sahi")])
        self.assertEqual(r["sahi"]["n_tiles"], 12)

    def test_a_plain_expert_gives_exactly_the_moe_panels_boxes(self):
        """Same checkpoint, same whole-image pass: on maritime/urban the two MoE panels must agree box for box."""
        for t in ("maritime", "urban"):
            self.assertEqual(self.sahi(t)["detections"], self.moe(t)["detections"], t)

    def test_vegetation_differs_from_the_plain_moe(self):
        self.assertNotEqual(self.sahi("vegetation")["detections"], self.moe("vegetation")["detections"])

    def test_top2_mixes_a_plain_and_a_sahi_expert(self):
        slot = self.reg.slots["gate"]; saved = slot.obj
        try:
            slot.obj = StubGate([0.45, 0.05, 0.50])                  # unsure -> maritime + vegetation
            r = self.reg.run(self.prep, group="ablation", only=["moe_sahi"])["results"][0]
        finally:
            slot.obj = saved
        self.assertEqual([(e["terrain"], e["mode"]) for e in r["moe"]["experts"]], [("vegetation", "sahi"), ("maritime", "plain")])
        self.assertEqual(r["sahi"]["n_tiles"], 12)                   # tiles come from the SAHI expert

    def test_status_exposes_the_modes(self):
        m = {x["id"]: x for x in self.reg.status()["models"]}
        self.assertEqual(m["moe_sahi"]["expert_mode"], {"maritime": "plain", "urban": "plain", "vegetation": "sahi"})

    def test_one_synthetic_stand_in_per_file(self):
        S = self.reg.slots
        self.assertIs(S["expert_tile:maritime"].obj, S["expert:maritime"].obj)
        self.assertIs(S["expert_tile:urban"].obj, S["expert:urban"].obj)
        self.assertIsNot(S["expert_tile:vegetation"].obj, S["expert:vegetation"].obj)


if __name__ == "__main__":
    unittest.main()
