"""Tests for server/sahi.py (tiling + merging).  Run: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from server import sahi as S                 # noqa: E402
from server.imaging import Prepared          # noqa: E402


class SliceTests(unittest.TestCase):
    def test_report_setting_gives_48_tiles_on_heridal(self):
        t = S.slice_bboxes(3000, 4000, 640, 640, 0.2, 0.2)
        self.assertEqual(len(t), 48)                                    # 6 rows x 8 columns
        self.assertEqual(len({b[1] for b in t}), 6)
        self.assertEqual(len({b[0] for b in t}), 8)

    def test_other_sizes(self):
        self.assertEqual(len(S.slice_bboxes(2160, 3840)), 32)           # SeaDronesSee frame
        self.assertEqual(len(S.slice_bboxes(1080, 1920)), 8)
        self.assertEqual(S.slice_bboxes(480, 640), [[0, 0, 640, 480]])  # smaller than a tile: one window

    def test_every_tile_is_inside_the_image_and_full_size(self):
        for h, w in [(3000, 4000), (1080, 1920), (1200, 1600), (700, 650)]:
            for x1, y1, x2, y2 in S.slice_bboxes(h, w):
                self.assertTrue(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h)
                self.assertEqual((x2 - x1, y2 - y1), (min(640, w), min(640, h)))

    def test_tiles_cover_every_pixel(self):
        h, w = 1000, 1500
        cover = np.zeros((h, w), dtype=bool)
        for x1, y1, x2, y2 in S.slice_bboxes(h, w):
            cover[y1:y2, x1:x2] = True
        self.assertTrue(cover.all())

    def test_neighbouring_tiles_overlap_by_20_percent(self):
        t = sorted(S.slice_bboxes(640, 2000), key=lambda b: b[0])
        self.assertEqual(t[0][2] - t[1][0], 128)                        # 640 * 0.2


class PostprocessTests(unittest.TestCase):
    def test_two_views_of_one_person_become_one_box_union_and_best_score(self):
        b = np.array([[100, 100, 120, 140], [104, 102, 126, 146]], dtype=float)
        ob, os_ = S.postprocess(b, np.array([0.9, 0.6]), "greedynmm", "ios", 0.5)
        self.assertEqual(len(ob), 1)
        np.testing.assert_allclose(ob[0], [100, 100, 126, 146])          # union
        self.assertAlmostEqual(float(os_[0]), 0.9)

    def test_plain_nms_keeps_the_best_box_unchanged(self):
        b = np.array([[100, 100, 120, 140], [104, 102, 126, 146]], dtype=float)
        ob, os_ = S.postprocess(b, np.array([0.6, 0.9]), "nms", "ios", 0.5)
        np.testing.assert_allclose(ob, [[104, 102, 126, 146]])
        self.assertAlmostEqual(float(os_[0]), 0.9)

    def test_far_apart_boxes_are_untouched(self):
        b = np.array([[0, 0, 10, 10], [500, 500, 510, 510]], dtype=float)
        ob, os_ = S.postprocess(b, np.array([0.5, 0.7]), "greedynmm")
        self.assertEqual(len(ob), 2)
        self.assertEqual(sorted(os_.tolist()), [0.5, 0.7])

    def test_ios_absorbs_a_small_box_inside_a_big_one_but_iou_does_not(self):
        b = np.array([[0, 0, 100, 100], [40, 40, 50, 50]], dtype=float)  # IoU 0.01, IoS 1.0
        self.assertEqual(len(S.postprocess(b, np.array([0.9, 0.8]), "nms", "ios", 0.5)[0]), 1)
        self.assertEqual(len(S.postprocess(b, np.array([0.9, 0.8]), "nms", "iou", 0.5)[0]), 2)

    def test_empty(self):
        ob, os_ = S.postprocess(np.zeros((0, 4)), np.zeros(0))
        self.assertEqual(len(ob), 0)


class FakeDetector:
    """Finds a 'person' wherever the tile has a bright 10x20 block; records what it was given."""

    def __init__(self, full_image_hits=None):
        self.shapes = []
        self.tile_kw = None
        self.full_kw = None
        self.full_called = 0
        self.full_image_hits = full_image_hits or []     # boxes the whole-image pass reports (full-image px)

    def detect_arrays(self, arrays, conf_floor, **kw):
        self.tile_kw = kw
        self.shapes = [a.shape for a in arrays]
        out = []
        for a in arrays:
            ys, xs = np.where(a[..., 0] > 200)
            out.append(np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9]], dtype=np.float32)
                       if len(xs) else np.zeros((0, 5), dtype=np.float32))
        return out

    def detect(self, prep, conf_floor, **kw):
        self.full_called += 1
        self.full_kw = kw
        return np.array(self.full_image_hits, dtype=np.float32).reshape(-1, 5)


class TeamRepoSettingsTests(unittest.TestCase):
    """The defaults must keep mirroring how the team repo runs SAHI (baselines/sahi, branch
    submission/sahi-baseline: slice 640, overlap 0.2, conf 0.001; SAHI defaults for everything else;
    NMS/IOU because conf < 0.1; yolov5-package NMS 0.45 / 1000 boxes per pass)."""

    def test_defaults(self):
        d = S.SahiSettings()
        self.assertEqual((d.slice_size, d.overlap), (640, 0.2))
        self.assertTrue(d.standard_pred)                                    # get_sliced_prediction default
        self.assertEqual((d.postprocess, d.match_metric, d.match_threshold), ("nms", "iou", 0.5))
        self.assertEqual((d.tile_nms_iou, d.tile_max_det), (0.45, 1000))

    def test_shipped_models_yaml_agrees_with_the_defaults(self):
        from server.config import load_config
        c = load_config()
        self.assertEqual(c.sahi, S.SahiSettings())
        self.assertEqual(c.detect_floor, 0.001)                             # the repo's sahi.eval.conf


class PredictTests(unittest.TestCase):
    def make(self, w, h, blocks):
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        for x, y in blocks:
            arr[y:y + 20, x:x + 10] = 255
        return Prepared(img=Image.fromarray(arr), sha="0" * 64, name="t")

    def test_boxes_are_mapped_back_to_full_image_coordinates(self):
        prep = self.make(2000, 1500, [(1500, 1100), (30, 40)])
        det = FakeDetector()
        # the FakeDetector reports one box per tile, so use a scene where each person is in exactly one tile region
        boxes, tiles = S.predict(det, prep, 0.001, S.SahiSettings())
        found = {tuple(np.round(b[:4]).astype(int)) for b in boxes}
        self.assertIn((1500, 1100, 1510, 1120), found)
        self.assertIn((30, 40, 40, 60), found)
        self.assertEqual(len(tiles), len(det.shapes))

    def test_a_person_in_the_overlap_of_two_tiles_is_reported_once(self):
        # tiles are 640 wide with a 128 px overlap: x in [512, 640) is seen by both of the first two columns
        prep = self.make(1200, 640, [(560, 100)])
        boxes, tiles = S.predict(FakeDetector(), prep, 0.001, S.SahiSettings())
        self.assertGreaterEqual(sum(1 for t in tiles if t[0] <= 560 < t[2]), 2)   # really seen twice
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0][:4], [560, 100, 570, 120])

    def test_tile_and_whole_image_passes_get_the_repo_nms_settings(self):
        prep = self.make(1200, 640, [(100, 100)])
        det = FakeDetector()
        S.predict(det, prep, 0.001, S.SahiSettings())
        self.assertEqual(det.tile_kw, {"nms_iou": 0.45, "max_det": 1000})
        self.assertEqual(det.full_kw, {"nms_iou": 0.45, "max_det": 1000})
        self.assertEqual(det.full_called, 1)

    def test_whole_image_pass_is_skipped_when_the_image_is_not_sliced(self):
        prep = self.make(600, 480, [(100, 100)])                            # smaller than one tile -> 1 window
        det = FakeDetector()
        S.predict(det, prep, 0.001, S.SahiSettings())
        self.assertEqual(det.full_called, 0)                                # SAHI: only if num_slices > 1

    def test_standard_pass_can_be_switched_off(self):
        det = FakeDetector()
        S.predict(det, self.make(1200, 640, [(100, 100)]), 0.001, S.SahiSettings(standard_pred=False))
        self.assertEqual(det.full_called, 0)

    def test_a_person_seen_by_a_tile_and_the_whole_image_pass_is_merged_by_nms_keeping_the_best_box(self):
        prep = self.make(1200, 640, [(100, 100)])                           # the tile finds [100,100,110,120] @0.9
        det = FakeDetector(full_image_hits=[[98, 99, 109, 122, 0.55]])      # whole-image pass: same person, worse box
        boxes, _ = S.predict(det, prep, 0.001, S.SahiSettings())
        self.assertEqual(len(boxes), 1)
        np.testing.assert_allclose(boxes[0], [100, 100, 110, 120, 0.9], atol=1e-4)   # best box kept, NOT a union

    def test_a_whole_image_detection_nobody_else_saw_survives(self):
        prep = self.make(1200, 640, [(100, 100)])
        det = FakeDetector(full_image_hits=[[800, 300, 812, 325, 0.4]])
        boxes, _ = S.predict(det, prep, 0.001, S.SahiSettings())
        self.assertEqual(len(boxes), 2)

    def test_no_detections(self):
        prep = self.make(1200, 640, [])
        boxes, _ = S.predict(FakeDetector(), prep, 0.001, S.SahiSettings())
        self.assertEqual(boxes.shape, (0, 5))


if __name__ == "__main__":
    unittest.main()
