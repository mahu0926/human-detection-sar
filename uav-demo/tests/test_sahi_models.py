"""SAHI panels that wrap other models.  Runs in synthetic mode (no checkpoints, no torch)."""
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
    import io
    rng = np.random.default_rng(0)
    arr = (rng.normal(110, 30, (h // 10, w // 10, 3)).clip(0, 255)).astype(np.uint8).repeat(10, 0).repeat(10, 1)
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "JPEG"); return buf.getvalue()


class ConfigTests(unittest.TestCase):
    def test_shipped_models_pair_every_sahi_panel_with_its_base(self):
        from server.config import load_config
        c = load_config()
        by_id = {m.id: m for m in c.models}
        self.assertEqual([m.id for m in c.models if m.group == "ablation"],
                         ["baseline_sahi", "md_downsampled_sahi", "md_weighted_sahi", "moe_sahi"])
        self.assertEqual({m.id: m.base for m in c.models if m.type == "sahi"},
                         {"baseline_sahi": "baseline", "md_downsampled_sahi": "md_downsampled",
                          "md_weighted_sahi": "md_weighted", "moe_sahi": "moe"})
        for m in c.models:
            if m.type == "sahi" and m.base:
                self.assertIsNone(m.checkpoint)                      # reuses the base model's detector

    def test_old_style_entry_pointing_at_a_main_checkpoint_is_paired_automatically(self):
        from server.config import load_config
        text = (ROOT / "models.yaml").read_text()
        text = text.replace("    base: baseline\n", "    checkpoint: ckp/baseline.pt\n", 1)   # the v7/v8 way of writing it
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.yaml"; p.write_text(text)
            c = load_config(p)
        m = next(x for x in c.models if x.id == "baseline_sahi")
        self.assertEqual((m.base, m.checkpoint), ("baseline", None))

    def test_tile_expert_set_is_wired_to_moe_sahi_only(self):
        from server.config import load_config
        c = load_config()
        by_id = {m.id: m for m in c.models}
        # MoE + SAHI: the tile-trained Heridal model for vegetation, the SAME files as the plain MoE for the other two
        self.assertEqual({t: p.name for t, p in c.experts_tile.items()},
                         {"maritime": "expert_maritime.pt", "urban": "expert_urban.pt",
                          "vegetation": "expert_vegetation_tile.pt"})
        self.assertEqual(c.experts_tile["maritime"], c.experts["maritime"])
        self.assertEqual(c.experts_tile["urban"], c.experts["urban"])
        self.assertNotEqual(c.experts_tile["vegetation"], c.experts["vegetation"])
        self.assertEqual(by_id["moe_sahi"].expert_set, "tile")
        self.assertEqual(by_id["moe"].expert_set, "standard")                 # the plain MoE keeps the original experts
        self.assertEqual({t: p.name for t, p in c.experts.items()},
                         {"maritime": "expert_maritime.pt", "urban": "expert_urban.pt", "vegetation": "expert_vegetation.pt"})

    def test_every_sahi_panel_is_paired_and_the_redundant_tile_trained_panel_is_gone(self):
        from server.config import load_config
        c = load_config()
        self.assertNotIn("tiletrained_sahi", {m.id for m in c.models})      # same weights as MoE + SAHI's vegetation expert
        self.assertTrue(all(m.base for m in c.models if m.type == "sahi"))
        self.assertEqual(c.experts_tile["vegetation"].name, "expert_vegetation_tile.pt")

    def test_the_sahi_study_numbers_survive_in_the_footnote(self):
        from server.config import load_config
        note = load_config().ablation_note
        for text in ("0.790", "0.356", "0.622", "0.294", "0.816", "0.448", "0.455", "0.597",     # Heridal
                     "0.851", "0.833", "0.986", "0.962",                                          # SeaDronesSee, NITC
                     "0.894", "0.565", "0.888", "0.538", "5,446", "1,177", "3,796"):              # MoE (+ SAHI)
            self.assertIn(text, note)
        self.assertNotIn("0.810", note)                                                           # the superseded numbers
        self.assertNotIn("0.574", note)

    def test_reported_numbers_of_the_moe_rows_are_the_team_split_results(self):
        from server.config import load_config
        by_id = {m.id: m for m in load_config().models}
        for mid, m50, m95 in (("moe", {"vegetation": 0.801, "maritime": 0.872, "urban": 0.992, "mean": 0.888},
                                      {"vegetation": 0.369, "maritime": 0.445, "urban": 0.800, "mean": 0.538}),
                              ("moe_sahi", {"vegetation": 0.820, "maritime": 0.872, "urban": 0.992, "mean": 0.894},
                                           {"vegetation": 0.448, "maritime": 0.445, "urban": 0.800, "mean": 0.565})):
            self.assertEqual(by_id[mid].benchmark["map50"], m50, mid)
            self.assertEqual(by_id[mid].benchmark["map5095"], m95, mid)
        self.assertEqual(by_id["md_weighted"].benchmark["map50"]["mean"], 0.888)                  # re-scored with the MoE script
        self.assertEqual(by_id["md_weighted"].benchmark["map5095"]["mean"], 0.545)
        self.assertEqual(by_id["baseline_sahi"].benchmark["map50"], {"vegetation": 0.622})        # Heridal only

    def test_reported_note_explains_where_the_rows_come_from(self):
        from server.config import load_config
        note = load_config().reported_note
        for text in ("in the report", "0.893", "0.549", "top-1"):
            self.assertIn(text, note)

    def test_bad_expert_set_is_rejected(self):
        from server.config import load_config
        text = (ROOT / "models.yaml").read_text().replace("expert_set: tile", "expert_set: nope", 1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.yaml"; p.write_text(text)
            with self.assertRaises(ValueError):
                load_config(p)

    def test_tile_expert_set_needs_an_entry_per_terrain(self):
        from server.config import load_config
        text = (ROOT / "models.yaml").read_text().replace("  urban:      ckp/expert_urban.pt\n", "", 1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.yaml"; p.write_text(text)
            with self.assertRaises(ValueError):
                load_config(p)

    def test_unknown_base_is_rejected(self):
        from server.config import load_config
        text = (ROOT / "models.yaml").read_text().replace("base: baseline\n", "base: nope\n", 1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.yaml"; p.write_text(text)
            with self.assertRaises(ValueError):
                load_config(p)


class RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["CKP_DIR"] = cls.tmp.name              # empty folder -> every model is synthetic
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

    def test_main_group_has_no_sahi_panels_and_ablation_has_four(self):
        main = self.reg.run(self.prep, group="main")["results"]
        abl = self.reg.run(self.prep, group="ablation")["results"]
        self.assertEqual([r["id"] for r in main], ["baseline", "md_downsampled", "md_weighted", "moe"])
        self.assertEqual([r["id"] for r in abl], ["baseline_sahi", "md_downsampled_sahi", "md_weighted_sahi", "moe_sahi"])
        for r in abl:
            if r["id"] == "moe_sahi":                                  # tiles only when the vegetation expert (SAHI) was routed
                self.assertEqual(r["sahi"]["n_tiles"], 12 if "vegetation" in r["moe"]["routed"] else 0)
            else:
                self.assertEqual(r["sahi"]["n_tiles"], 12)            # 2000x1500 -> 4 columns x 3 rows

    def test_only_runs_just_the_requested_models(self):
        r = self.reg.run(self.prep, group="ablation", only=["moe_sahi"])["results"]
        self.assertEqual([x["id"] for x in r], ["moe_sahi"])

    def test_moe_sahi_reports_the_routing(self):
        r = self.reg.run(self.prep, group="ablation", only=["moe_sahi"])["results"][0]
        self.assertTrue(r["moe"]["routed"])
        self.assertIn("gate_ms", r["moe"])

    def test_moe_sahi_uses_tile_experts_and_the_plain_moe_does_not(self):
        keys = lambda mid: self.reg._slot_keys(self.reg._entry(mid))
        self.assertEqual(keys("moe"), ["gate", "expert:maritime", "expert:urban", "expert:vegetation"])
        self.assertEqual(keys("moe_sahi"), ["gate", "expert_tile:maritime", "expert_tile:urban", "expert_tile:vegetation"])
        self.assertEqual(keys("baseline_sahi"), ["baseline"])                 # wrapped single models are unchanged

    def test_moe_sahi_reports_which_expert_files_ran(self):
        r = self.reg.run(self.prep, group="ablation", only=["moe_sahi"])["results"][0]
        self.assertEqual(r["moe"]["expert_set"], "tile")
        expected = {"maritime": "expert_maritime.pt", "urban": "expert_urban.pt", "vegetation": "expert_vegetation_tile.pt"}
        files = [(e["terrain"], e["file"]) for e in r["moe"]["experts"]]
        self.assertTrue(files)
        self.assertEqual(files, [(t, expected[t]) for t, _ in files])
        self.assertEqual([e["terrain"] for e in r["moe"]["experts"]], r["moe"]["routed"])

    def test_plain_moe_still_runs_the_original_experts(self):
        r = self.reg.run(self.prep, group="main", only=["moe"])["results"][0]
        self.assertNotIn("experts", r["moe"])                                  # (its expert_ms is keyed by terrain as before)
        self.assertTrue(set(r["moe"]["expert_ms"]) <= {"maritime", "urban", "vegetation"})

    # ---- manual routing: one selection drives both MoE panels and skips the gate
    def test_manual_route_skips_the_gate_for_the_moe_panel(self):
        out = self.reg.run(self.prep, group="main", only=["moe"], route="urban")
        r = out["results"][0]
        self.assertEqual((r["moe"]["manual"], r["moe"]["routed"], r["moe"]["top2"]), ("urban", ["urban"], False))
        self.assertEqual(r["moe"]["gate_ms"], 0.0)                              # the gate did not run for routing
        self.assertEqual(list(r["moe"]["expert_ms"]), ["urban"])
        g = out["gate"]
        self.assertEqual((g["manual"], g["routed"], g["top2"]), ("urban", ["urban"], False))
        self.assertIsNotNone(g["gate_choice"])                                  # what the gate alone would have said
        self.assertEqual(g["gate_choice"], g["predicted"])

    def test_manual_route_drives_moe_sahi_with_the_matching_tile_expert(self):
        for terrain in ("maritime", "urban", "vegetation"):
            r = self.reg.run(self.prep, group="ablation", only=["moe_sahi"], route=terrain)["results"][0]
            self.assertEqual(r["moe"]["manual"], terrain)
            file = "expert_vegetation_tile.pt" if terrain == "vegetation" else f"expert_{terrain}.pt"
            self.assertEqual([(e["terrain"], e["file"]) for e in r["moe"]["experts"]], [(terrain, file)])
            self.assertEqual(r["moe"]["gate_ms"], 0.0)

    def test_without_a_route_the_gate_decides_as_before(self):
        out = self.reg.run(self.prep, group="main", only=["moe"])
        self.assertIsNone(out["results"][0]["moe"]["manual"])
        self.assertNotIn("manual", out["gate"])

    def test_other_models_ignore_the_route(self):
        a = self.reg.run(self.prep, group="main", only=["baseline", "md_weighted"])["results"]
        b = self.reg.run(self.prep, group="main", only=["baseline", "md_weighted"], route="maritime")["results"]
        self.assertEqual([x["detections"] for x in a], [x["detections"] for x in b])

    def test_unknown_route_is_rejected(self):
        with self.assertRaises(ValueError):
            self.reg.run(self.prep, group="main", only=["moe"], route="forest")

    def test_manual_route_only_needs_the_chosen_experts_checkpoint(self):
        keys = lambda mid, route=None: self.reg._keys_for(self.reg._entry(mid), route)
        self.assertEqual(keys("moe"), ["gate", "expert:maritime", "expert:urban", "expert:vegetation"])
        self.assertEqual(keys("moe", "urban"), ["expert:urban"])                # no gate, no other experts
        self.assertEqual(keys("moe_sahi", "urban"), ["expert_tile:urban"])
        self.assertEqual(keys("baseline", "urban"), ["baseline"])               # not a MoE: unaffected

    def test_status_says_only_the_vegetation_expert_is_tile_trained(self):
        self.assertEqual(self.reg.status()["tile_trained"], ["vegetation"])

    def test_status_exposes_the_pairing(self):
        models = {m["id"]: m for m in self.reg.status()["models"]}
        self.assertEqual(models["md_weighted_sahi"]["base"], "md_weighted")
        self.assertEqual(models["moe_sahi"]["base"], "moe")
        self.assertIsNone(models["baseline"]["base"])

    def test_ground_truth_metrics_flow_through_sahi_panels(self):
        gt = np.array([[100, 100, 130, 160]], dtype=float)
        r = self.reg.run(self.prep, gt=gt, gt_source="t", group="ablation", only=["baseline_sahi"])["results"][0]
        self.assertIn("ap50", r["metrics"])
        self.assertTrue(all("gt" in d for d in r["detections"]))


if __name__ == "__main__":
    unittest.main()
