"""Tests for server/metrics.py and server/groundtruth.py.  Run: python -m unittest discover -s tests -v"""
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from server import metrics as M            # noqa: E402
from server.groundtruth import LabelIndex  # noqa: E402

GT = np.array([[10, 10, 30, 50], [100, 100, 120, 140]], dtype=float)


class MatchGreedyTests(unittest.TestCase):
    def test_each_gt_claimed_once_highest_score_first(self):
        boxes = np.array([[10, 10, 30, 50], [11, 10, 31, 50], [100, 100, 120, 140]], dtype=float)  # sorted by score
        self.assertEqual(M.match_greedy(boxes, GT, 0.5).tolist(), [0, -1, 1])

    def test_threshold(self):
        box = np.array([[10, 10, 30, 30]], dtype=float)          # IoU with GT[0] is exactly 0.5
        self.assertEqual(M.match_greedy(box, GT[:1], 0.5).tolist(), [0])
        self.assertEqual(M.match_greedy(box, GT[:1], 0.6).tolist(), [-1])

    def test_empty_inputs(self):
        self.assertEqual(M.match_greedy(np.zeros((0, 4)), GT).tolist(), [])
        self.assertEqual(M.match_greedy(GT, np.zeros((0, 4))).tolist(), [-1, -1])

    def test_prefix_property_used_by_the_live_slider(self):
        """Matches of the top-k detections must equal matching only those k (so TP/FP at any
        confidence threshold can be derived from a single pass)."""
        rng = np.random.default_rng(1)
        gt = rng.uniform(0, 500, (12, 2)); gt = np.hstack([gt, gt + rng.uniform(15, 40, (12, 2))])
        det = gt[rng.integers(0, 12, 40)] + rng.normal(0, 6, (40, 4))      # jittered, with duplicates
        full = M.match_greedy(det, gt, 0.5)
        for k in (1, 5, 17, 40):
            self.assertEqual(M.match_greedy(det[:k], gt, 0.5).tolist(), full[:k].tolist())


class AveragePrecisionTests(unittest.TestCase):
    def test_perfect_detector_scores_1(self):
        self.assertAlmostEqual(M.average_precision(np.array([True, True]), 2), 1.0, places=6)

    def test_no_detections_is_zero_and_no_ground_truth_is_undefined(self):
        self.assertEqual(M.average_precision(np.array([], dtype=bool), 2), 0.0)
        self.assertIsNone(M.average_precision(np.array([False]), 0))

    def test_all_false_positives_is_zero(self):
        self.assertAlmostEqual(M.average_precision(np.array([False, False]), 2), 0.0, places=6)

    def test_half_the_people_found_is_about_half(self):
        # COCO 101-point: recall levels 0.00..0.50 reached (51 of 101) with precision 1
        self.assertAlmostEqual(M.average_precision(np.array([True]), 2), 51 / 101, places=6)
        self.assertAlmostEqual(M.average_precision(np.array([True]), 8), 13 / 101, places=6)   # 1 of 8

    def test_false_alarm_ranked_first_hurts(self):
        good = M.average_precision(np.array([True, True, False]), 2)     # FP is the least confident
        bad = M.average_precision(np.array([False, True, True]), 2)      # FP is the most confident
        self.assertAlmostEqual(good, 1.0, places=6)
        self.assertAlmostEqual(bad, 2 / 3, places=6)                     # precision 2/3 at full recall

    def test_yolov5_variant_is_generous_on_few_people(self):
        """Documents why the demo does NOT use YOLOv5's compute_ap for single images."""
        self.assertAlmostEqual(M.average_precision(np.array([True, True]), 2, "yolov5"), 0.995, places=3)
        self.assertAlmostEqual(M.average_precision(np.array([True]), 2, "yolov5"), 0.75, places=2)
        self.assertAlmostEqual(M.average_precision(np.array([True]), 8, "yolov5"), 0.5625, places=2)

    def test_variants_agree_when_recall_is_complete_and_precision_high(self):
        tp = np.array([True] * 50)
        self.assertAlmostEqual(M.average_precision(tp, 50, "coco"), 1.0, places=6)
        self.assertAlmostEqual(M.average_precision(tp, 50, "yolov5"), 0.995, places=3)

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            M.average_precision(np.array([True]), 1, "nope")


class EvaluateTests(unittest.TestCase):
    def test_exact_boxes_score_the_ceiling_at_every_iou(self):
        ev = M.evaluate(GT.copy(), GT)
        self.assertAlmostEqual(ev["ap50"], 1.0, places=6)
        self.assertAlmostEqual(ev["ap5095"], 1.0, places=6)
        self.assertEqual(ev["gt_idx"].tolist(), [0, 1])

    def test_loose_boxes_keep_ap50_but_lose_ap50_95(self):
        # shift by 4px: IoU ~0.67 -> a TP at 0.5/0.55/0.6/0.65 only
        shifted = GT + np.array([4, 0, 4, 0])
        ev = M.evaluate(shifted, GT)
        self.assertAlmostEqual(ev["ap50"], 1.0, places=6)
        self.assertLess(ev["ap5095"], 0.5)
        self.assertGreater(ev["ap5095"], 0.2)

    def test_no_ground_truth(self):
        ev = M.evaluate(GT, np.zeros((0, 4)))
        self.assertIsNone(ev["ap50"]); self.assertIsNone(ev["ap5095"])
        self.assertEqual(ev["gt_idx"].tolist(), [-1, -1])

    def test_missed_everything(self):
        ev = M.evaluate(np.array([[500, 500, 520, 540]], dtype=float), GT)
        self.assertEqual(ev["ap50"], 0.0)
        self.assertEqual(ev["gt_idx"].tolist(), [-1])


class FalseAlarmKindTests(unittest.TestCase):
    """Why a detection did not count: nothing there / right place but box off / duplicate."""

    GT1 = np.array([[100, 100, 112, 120]], dtype=float)          # a 12x20 px person

    def kinds(self, boxes, gt=None):
        return M.evaluate(np.array(boxes, dtype=float), self.GT1 if gt is None else gt)["fp_kind"]

    def test_correct_detection_has_no_kind(self):
        self.assertEqual(self.kinds([[100, 100, 112, 120]]), [None])

    def test_nothing_there(self):
        self.assertEqual(self.kinds([[300, 300, 312, 320]]), ["bg"])

    def test_right_place_but_box_off_is_loc(self):
        # shifted 6 px -> IoU 0.33: not a match at 0.5, but clearly on the person
        self.assertEqual(self.kinds([[106, 100, 118, 120]]), ["loc"])

    def test_second_box_on_a_claimed_person_is_dup(self):
        self.assertEqual(self.kinds([[100, 100, 112, 120], [101, 100, 113, 120]]), [None, "dup"])

    def test_barely_touching_is_still_nothing_there(self):
        self.assertEqual(self.kinds([[111, 100, 123, 120]]), ["bg"])        # IoU ~0.04 < 0.1

    def test_a_loc_box_costs_a_false_alarm_and_a_missed_person(self):
        ev = M.evaluate(np.array([[106, 100, 118, 120]], dtype=float), self.GT1)
        self.assertEqual(ev["gt_idx"].tolist(), [-1])              # FP ...
        self.assertEqual(int((ev["gt_idx"] >= 0).sum()), 0)        # ... and the person (FN) is unclaimed

    def test_no_people_in_image_everything_is_nothing_there(self):
        self.assertEqual(M.evaluate(np.array([[1, 1, 5, 5]], dtype=float), np.zeros((0, 4)))["fp_kind"], ["bg"])

    def test_no_detections(self):
        self.assertEqual(M.evaluate(np.zeros((0, 4)), self.GT1)["fp_kind"], [])


class ParseLabelTests(unittest.TestCase):
    def test_pixels_class_filter_and_junk(self):
        txt = "0 0.5 0.5 0.1 0.2\n1 0.25 0.25 0.5 0.5 0.9\n\nbad line\nx y z w h\n"
        b = M.parse_yolo_labels(txt, 200, 100)
        np.testing.assert_allclose(b, [[90, 40, 110, 60], [0, 0, 100, 50]])
        self.assertEqual(len(M.parse_yolo_labels(txt, 200, 100, {0})), 1)
        self.assertEqual(M.parse_yolo_labels("", 10, 10).shape, (0, 4))


class LabelIndexTests(unittest.TestCase):
    def test_finds_by_stem_recursively_and_picks_up_new_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "heridal" / "labels").mkdir(parents=True)
            (root / "heridal" / "labels" / "a1.txt").write_text("0 .5 .5 .1 .1")
            idx = LabelIndex([root, root / "missing_dir"])
            self.assertEqual(idx.find("a1").name, "a1.txt")
            self.assertIsNone(idx.find("nope"))
            (root / "b2.txt").write_text("0 .5 .5 .1 .1")
            idx._scanned -= 10                       # allow the rate-limited re-scan
            self.assertEqual(idx.find("b2").name, "b2.txt")
            self.assertEqual(len(idx), 2)


if __name__ == "__main__":
    unittest.main()
