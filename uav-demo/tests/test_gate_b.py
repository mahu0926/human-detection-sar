"""Gate B (CLIP semantic gate) and the Gate A / Gate B / manual routing choice.  No torch or open_clip needed:
the CLIP image encoder is replaced by made-up feature vectors and stub gates."""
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

from server import semantic as S  # noqa: E402

CLASSES = ["maritime", "urban", "vegetation"]


def jpeg_bytes(w=2000, h=1500, seed=0):
    rng = np.random.default_rng(seed)
    arr = (rng.normal(110, 30, (h // 10, w // 10, 3)).clip(0, 255)).astype(np.uint8).repeat(10, 0).repeat(10, 1)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG")
    return buf.getvalue()


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def make_state(alpha=0.5, tau=0.6, probe_scale=20.0):
    """A tiny Gate B: 3 classes in a 4-d feature space; class k <-> axis k (axis 3 is 'nothing in particular')."""
    eye = np.eye(3, 4, dtype=np.float32)
    return S.GateBState(head_w=eye * probe_scale, head_b=np.zeros(3, np.float32), text_w=eye.copy(),
                        alpha=alpha, tau=tau, class_names=list(CLASSES))


class BlendTests(unittest.TestCase):
    def test_probabilities_sum_to_one_and_blend_is_the_alpha_mix(self):
        st = make_state(alpha=0.3)
        f = unit([0.9, 0.3, 0.2, 0.1])[None, :]
        p = S.blend_probs(f, st.head_w, st.head_b, st.text_w, st.alpha)
        for k in ("probe", "zeroshot", "blend"):
            np.testing.assert_allclose(p[k].sum(-1), 1.0, atol=1e-9)
        np.testing.assert_allclose(p["blend"], 0.3 * p["probe"] + 0.7 * p["zeroshot"])

    def test_zero_shot_uses_the_logit_scale(self):
        st = make_state()
        f = unit([1.0, 0.8, 0.0, 0.0])[None, :]
        soft = S.blend_probs(f, st.head_w, st.head_b, st.text_w, 0.0, scale=1.0)["zeroshot"]
        sharp = S.blend_probs(f, st.head_w, st.head_b, st.text_w, 0.0, scale=100.0)["zeroshot"]
        self.assertGreater(sharp.max(), soft.max())

    def test_abstain_when_votes_disagree_or_blend_is_low(self):
        agree = np.array([[0.9, 0.05, 0.05]])
        other = np.array([[0.1, 0.8, 0.1]])
        # disagreement alone is enough, even when the blend is confident
        self.assertTrue(S.abstain_mask(agree, other, np.array([[0.9, 0.05, 0.05]]), tau=0.6)[0])
        # agreement but a flat blend
        flat = np.array([[0.4, 0.3, 0.3]])
        self.assertTrue(S.abstain_mask(flat, flat, flat, tau=0.6)[0])
        # agreement and a confident blend: trust it
        self.assertFalse(S.abstain_mask(agree, agree, agree, tau=0.6)[0])


class DecideTests(unittest.TestCase):
    def test_a_clear_image_is_not_unsure(self):
        r = S.decide(unit([1, 0.05, 0.05, 0.02]).astype(np.float32), make_state())
        self.assertEqual(int(r["probs"].argmax()), 0)
        self.assertFalse(r["unsure"])
        self.assertEqual((r["disagree"], r["low_confidence"]), (False, False))

    def test_votes_that_disagree_make_it_unsure(self):
        st = make_state(probe_scale=30.0)
        st.head_w = np.array([[0, 30, 0, 0], [30, 0, 0, 0], [0, 0, 30, 0]], np.float32)   # probe: axis 0 -> urban
        r = S.decide(unit([1, 0.1, 0.1, 0.1]).astype(np.float32), st)                        # zero-shot: axis 0 -> maritime
        self.assertTrue(r["disagree"])
        self.assertTrue(r["unsure"])
        self.assertEqual((int(r["probe"].argmax()), int(r["zeroshot"].argmax())), (1, 0))

    def test_a_low_blend_makes_it_unsure_even_when_the_votes_agree(self):
        st = make_state(probe_scale=1.0, tau=0.99)
        r = S.decide(unit([1, 0.9, 0.9, 0.5]).astype(np.float32), st)
        self.assertFalse(r["disagree"])
        self.assertTrue(r["low_confidence"])
        self.assertTrue(r["unsure"])

    def test_tau_and_alpha_are_reported(self):
        r = S.decide(unit([1, 0, 0, 0]).astype(np.float32), make_state(alpha=0.4, tau=0.55))
        self.assertEqual((r["alpha"], r["tau"]), (0.4, 0.55))


class StateTests(unittest.TestCase):
    def ckpt(self, **over):
        c = {"head_w": np.zeros((3, 8), np.float32), "head_b": np.zeros(3, np.float32), "text_w": np.zeros((3, 8), np.float32),
             "alpha": 0.5, "tau": 0.6, "class_names": CLASSES, "clip_model": "ViT-B-32", "clip_pretrained": "openai"}
        c.update(over)
        return c

    def test_the_repos_file_layout_is_read(self):
        st = S.state_from_checkpoint(self.ckpt())
        self.assertEqual((st.alpha, st.tau, st.class_names, st.clip_model), (0.5, 0.6, CLASSES, "ViT-B-32"))

    def test_missing_key_is_a_clear_error(self):
        c = self.ckpt(); del c["text_w"]
        with self.assertRaises(ValueError) as cm:
            S.state_from_checkpoint(c)
        self.assertIn("text_w", str(cm.exception))

    def test_inconsistent_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            S.state_from_checkpoint(self.ckpt(head_b=np.zeros(2, np.float32)))


class GateImageTests(unittest.TestCase):
    """prepare_gate_image mirrors the team repo's moe/cache.py: short side 320, then one JPEG round trip."""

    def test_short_side_is_320_for_landscape_and_portrait(self):
        from server.imaging import prepare_gate_image
        self.assertEqual(prepare_gate_image(Image.new("RGB", (4000, 3000))).size, (427, 320))
        self.assertEqual(prepare_gate_image(Image.new("RGB", (1280, 720))).size, (569, 320))
        self.assertEqual(prepare_gate_image(Image.new("RGB", (720, 1280))).size, (320, 569))

    def test_small_images_are_scaled_up_like_the_repo_does(self):
        from server.imaging import prepare_gate_image
        self.assertEqual(prepare_gate_image(Image.new("RGB", (160, 160))).size, (320, 320))

    def test_it_really_goes_through_jpeg(self):
        from server.imaging import prepare_gate_image
        rng = np.random.default_rng(1)
        img = Image.fromarray(rng.integers(0, 256, (400, 500, 3), dtype=np.uint8))
        out = np.asarray(prepare_gate_image(img), dtype=int)
        direct = np.asarray(img.resize((400, 320), Image.LANCZOS, reducing_gap=3.0), dtype=int)
        self.assertEqual(out.shape, direct.shape)
        self.assertGreater(np.abs(out - direct).max(), 0)          # JPEG changed the pixels

    def test_the_prepared_copy_is_made_once_per_upload(self):
        from server.imaging import decode_image
        prep = decode_image(jpeg_bytes(), "t.jpg")
        self.assertIs(prep.gate_image, prep.gate_image)


class ConfigTests(unittest.TestCase):
    def test_shipped_config_has_gate_b(self):
        from server.config import load_config
        c = load_config()
        self.assertEqual(c.gate_b.checkpoint.name, "semantic_gate.pt")
        self.assertIsNone(c.gate_b.clip_weights)
        self.assertEqual(c.gate_b.scale, 100.0)

    def test_an_older_models_yaml_without_gate_b_still_offers_it(self):
        from server.config import load_config
        text = (ROOT / "models.yaml").read_text()
        i, j = text.index("gate_b:\n"), text.index("# --- MoE experts")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.yaml"; p.write_text(text[:i] + text[j:])
            c = load_config(p)
        self.assertEqual(c.gate_b.checkpoint.name, "semantic_gate.pt")

    def test_ckp_dir_applies_to_the_gate_b_file_name(self):
        from server.config import load_config
        os.environ["CKP_DIR"] = "/somewhere/else"
        try:
            self.assertEqual(str(load_config().gate_b.checkpoint), "/somewhere/else/semantic_gate.pt")
        finally:
            os.environ.pop("CKP_DIR")

    def test_a_local_clip_weights_path_is_read(self):
        from server.config import load_config
        text = (ROOT / "models.yaml").read_text().replace("clip_weights: null", "clip_weights: /w/open_clip_model.safetensors")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.yaml"; p.write_text(text)
            self.assertEqual(str(load_config(p).gate_b.clip_weights), "/w/open_clip_model.safetensors")


class ParseRouteTests(unittest.TestCase):
    def test_every_value_the_page_can_send(self):
        from server.routing import parse_route
        self.assertEqual(parse_route("", CLASSES), ("", "a"))                  # Gate A is the default
        self.assertEqual(parse_route("auto", CLASSES), ("", "a"))
        self.assertEqual(parse_route("gate_a", CLASSES), ("", "a"))
        self.assertEqual(parse_route("gate_b", CLASSES), ("", "b"))
        self.assertEqual(parse_route("  Urban ", CLASSES), ("urban", "a"))     # manual: gate skipped
        for t in CLASSES:
            self.assertEqual(parse_route(t, CLASSES)[0], t)

    def test_junk_is_rejected(self):
        from server.routing import parse_route
        for bad in ("forest", "gate_c", "b"):
            with self.assertRaises(ValueError):
                parse_route(bad, CLASSES)


class StubGate:
    """A gate whose answer the test chooses."""
    synthetic = True

    def __init__(self, **out):
        self.out = out

    def infer(self, prep):
        return dict(self.out)


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["CKP_DIR"] = cls.tmp.name               # empty folder -> everything synthetic
        os.environ["LABELS_DIRS"] = cls.tmp.name
        from server.config import load_config
        from server.imaging import decode_image
        from server.registry import Registry
        cls.reg = Registry(load_config())
        cls.prep = decode_image(jpeg_bytes(), "t.jpg")

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CKP_DIR", None); os.environ.pop("LABELS_DIRS", None)
        cls.tmp.cleanup()

    def setUp(self):
        self.saved = {k: self.reg.slots[k].obj for k in ("gate", "gate_b")}
        self.status = {k: self.reg.slots[k].status for k in ("gate", "gate_b")}

    def tearDown(self):
        for k, o in self.saved.items():
            self.reg.slots[k].obj = o
            self.reg.slots[k].status = self.status[k]

    def stub_b(self, probs, probe, zero, disagree=False, low=False, tau=0.6):
        self.reg.slots["gate_b"].obj = StubGate(probs=np.array(probs), probe=np.array(probe), zeroshot=np.array(zero),
                                                unsure=disagree or low, disagree=disagree, low_confidence=low, tau=tau, alpha=0.5)

    # ---- plumbing
    def test_gate_a_is_the_default(self):
        out = self.reg.run(self.prep, group="main", only=["moe"])
        self.assertEqual(out["gate"]["kind"], "a")
        self.assertEqual(out["results"][0]["moe"]["gate"], "a")
        self.assertNotIn("probe", out["gate"])

    def test_gate_b_reports_its_two_votes(self):
        out = self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")
        g = out["gate"]
        self.assertEqual(g["kind"], "b")
        for k in ("probs", "probe", "zeroshot"):
            self.assertEqual(len(g[k]), 3)
        self.assertIn("votes_disagree", g)
        self.assertIn("low_confidence", g)
        self.assertEqual(out["results"][0]["moe"]["gate"], "b")

    def test_unknown_gate_is_rejected(self):
        with self.assertRaises(ValueError):
            self.reg.run(self.prep, group="main", only=["moe"], gate_kind="c")

    def test_gate_b_needs_its_own_slot_and_a_manual_route_needs_neither_gate(self):
        keys = lambda mid, route=None, kind="a": self.reg._keys_for(self.reg._entry(mid), route, kind)
        self.assertEqual(keys("moe")[0], "gate")
        self.assertEqual(keys("moe", None, "b"), ["gate_b", "expert:maritime", "expert:urban", "expert:vegetation"])
        self.assertEqual(keys("moe_sahi", None, "b")[0], "gate_b")
        self.assertEqual(keys("moe_sahi", None, "b")[1], "expert_tile:maritime")
        self.assertEqual(keys("moe", "urban", "b"), ["expert:urban"])
        self.assertEqual(keys("baseline", None, "b"), ["baseline"])

    def test_status_describes_gate_b(self):
        gb = self.reg.status()["gate_b"]
        self.assertEqual(gb["status"], "synthetic")        # no checkpoint in the empty folder
        self.assertIn("warning", gb)

    # ---- the routing rule of each gate
    def test_gate_a_rule_is_unchanged(self):
        self.reg.slots["gate"].obj = StubGate(probs=np.array([0.5, 0.3, 0.2]), unsure=None)
        g = self.reg.run(self.prep, group="main", only=["moe"])["gate"]
        self.assertEqual((g["uncertain"], g["top2"], g["routed"], g["threshold"]), (True, True, ["maritime", "urban"], 0.75))
        self.reg.slots["gate"].obj = StubGate(probs=np.array([0.1, 0.05, 0.85]), unsure=None)
        g = self.reg.run(self.prep, group="main", only=["moe"])["gate"]
        self.assertEqual((g["uncertain"], g["top2"], g["routed"]), (False, False, ["vegetation"]))

    def test_gate_b_confident_routes_to_one_expert(self):
        self.stub_b([0.05, 0.05, 0.9], [0.02, 0.03, 0.95], [0.08, 0.07, 0.85])
        out = self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")
        g = out["gate"]
        self.assertEqual((g["uncertain"], g["top2"], g["routed"], g["threshold"]), (False, False, ["vegetation"], 0.6))
        self.assertEqual(list(out["results"][0]["moe"]["expert_ms"]), ["vegetation"])

    def test_gate_b_disagreement_adds_the_runner_up_even_when_the_blend_is_confident(self):
        # the blend (0.7) is above tau but the probe says urban and zero-shot says maritime: unsure, runner-up = urban
        self.stub_b([0.7, 0.2, 0.1], [0.3, 0.6, 0.1], [0.9, 0.05, 0.05], disagree=True)
        out = self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")
        g = out["gate"]
        self.assertEqual((g["uncertain"], g["top2"], g["routed"]), (True, True, ["maritime", "urban"]))
        self.assertEqual((g["votes_disagree"], g["low_confidence"]), (True, False))
        self.assertEqual(list(out["results"][0]["moe"]["expert_ms"]), ["maritime", "urban"])

    def test_gate_b_low_blend_alone_is_enough(self):
        self.stub_b([0.45, 0.35, 0.2], [0.5, 0.3, 0.2], [0.4, 0.4, 0.2], low=True)
        g = self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")["gate"]
        self.assertEqual((g["top2"], g["routed"], g["low_confidence"], g["votes_disagree"]), (True, ["maritime", "urban"], True, False))

    def test_gate_b_confident_but_flagged_is_not_decided_by_gate_a_threshold(self):
        # 0.9 would pass Gate A's 0.75 rule; Gate B's own flag decides for Gate B
        self.stub_b([0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.9, 0.05, 0.05], disagree=True)
        self.assertTrue(self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")["gate"]["top2"])

    # ---- one selection drives both MoE panels
    def test_gate_b_also_routes_moe_sahi_with_the_tile_experts(self):
        self.stub_b([0.7, 0.2, 0.1], [0.3, 0.6, 0.1], [0.9, 0.05, 0.05], disagree=True)
        r = self.reg.run(self.prep, group="ablation", only=["moe_sahi"], gate_kind="b")["results"][0]
        self.assertEqual(r["moe"]["gate"], "b")
        self.assertEqual(r["moe"]["routed"], ["maritime", "urban"])
        self.assertEqual([(e["terrain"], e["file"]) for e in r["moe"]["experts"]],
                         [("maritime", "expert_maritime.pt"), ("urban", "expert_urban.pt")])   # MoE + SAHI: same files as the plain MoE
        self.assertGreater(r["moe"]["gate_ms"], -1)

    def test_manual_route_beats_either_gate(self):
        for kind in ("a", "b"):
            out = self.reg.run(self.prep, group="main", only=["moe"], route="urban", gate_kind=kind)
            r = out["results"][0]
            self.assertEqual((r["moe"]["manual"], r["moe"]["routed"], r["moe"]["gate_ms"]), ("urban", ["urban"], 0.0))
            self.assertIsNotNone(out["gate"]["gate_choice"])

    def test_other_models_ignore_the_gate_choice(self):
        a = self.reg.run(self.prep, group="main", only=["baseline", "md_weighted"])["results"]
        b = self.reg.run(self.prep, group="main", only=["baseline", "md_weighted"], gate_kind="b")["results"]
        self.assertEqual([x["detections"] for x in a], [x["detections"] for x in b])

    # ---- Gate B unavailable
    def test_gate_b_absent_marks_only_the_moe_panels(self):
        slot = self.reg.slots["gate_b"]
        slot.status, slot.message, slot.obj = "absent", "optional checkpoint not found - Gate B is unavailable", None
        out = self.reg.run(self.prep, group="main", gate_kind="b")
        by = {r["id"]: r for r in out["results"]}
        self.assertEqual(by["moe"]["status"], "absent")
        self.assertEqual(by["baseline"]["status"], "synthetic")                       # untouched
        self.assertIsNone(out["gate"]["probs"])
        self.assertEqual(out["gate"]["status"], "absent")
        # Gate A still works on the same registry
        self.assertTrue(self.reg.run(self.prep, group="main", only=["moe"])["results"][0]["detections"] is not None)
        self.assertEqual(self.reg.run(self.prep, group="main", only=["moe"])["results"][0]["status"], "synthetic")
        # ... and so does a manual route, which needs no gate at all
        self.assertEqual(self.reg.run(self.prep, group="main", only=["moe"], route="urban", gate_kind="b")["results"][0]["status"], "synthetic")

    def test_gate_b_error_reports_a_message_instead_of_crashing(self):
        slot = self.reg.slots["gate_b"]
        slot.status, slot.message, slot.obj = "error", "RuntimeError: Gate B needs the open_clip package", None
        r = self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")["results"][0]
        self.assertEqual(r["status"], "error")
        self.assertIn("open_clip", r["message"])

    def test_gate_inference_failure_is_reported_not_raised(self):
        class Boom:
            synthetic = False
            def infer(self, prep): raise RuntimeError("cuda out of memory")
        self.reg.slots["gate_b"].obj = Boom()
        slot = self.reg.slots["gate_b"]
        try:
            r = self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")["results"][0]
        finally:
            slot.message = ""
        self.assertEqual(r["status"], "error")
        self.assertIn("Gate B failed", r["message"])

    def test_synthetic_gate_b_is_deterministic_and_flags_itself(self):
        a = self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")
        b = self.reg.run(self.prep, group="main", only=["moe"], gate_kind="b")
        self.assertEqual(a["gate"]["probs"], b["gate"]["probs"])
        self.assertTrue(a["results"][0]["synthetic"])


if __name__ == "__main__":
    unittest.main()
