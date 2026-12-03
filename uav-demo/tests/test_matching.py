"""Tests for the scoring helpers used by scripts/pick_demo_images.py.
Run:  python -m unittest discover -s tests -v   (from the project root, venv active)
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("pick", ROOT / "scripts" / "pick_demo_images.py")
pick = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pick)


def det(x1, y1, x2, y2, s):
    return {"box": [x1, y1, x2, y2], "score": s}


GT = np.array([[10, 10, 30, 50], [100, 100, 120, 140]], dtype=float)


class MatchTests(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(pick.match([det(10, 10, 30, 50, .9), det(100, 100, 120, 140, .8)], GT, .25), (2, 0, 0))

    def test_nothing_predicted(self):
        self.assertEqual(pick.match([], GT, .25), (0, 0, 2))

    def test_no_ground_truth(self):
        self.assertEqual(pick.match([det(1, 1, 5, 5, .9)], np.zeros((0, 4)), .25), (0, 1, 0))

    def test_below_confidence_is_ignored(self):
        self.assertEqual(pick.match([det(10, 10, 30, 50, .2)], GT, .25), (0, 0, 2))

    def test_shifted_box_below_iou_is_fp_and_fn(self):
        # 20x40 box shifted 15px right -> IoU = 5*40 / (800+800-200) ~ 0.14
        self.assertEqual(pick.match([det(25, 10, 45, 50, .9)], GT, .25), (0, 1, 2))

    def test_duplicate_detection_is_a_false_positive(self):
        self.assertEqual(pick.match([det(10, 10, 30, 50, .9), det(11, 10, 31, 50, .8)], GT, .25), (1, 1, 1))

    def test_highest_score_claims_the_gt_first(self):
        # both overlap gt[0]; the better-scored, better-fitting one must win, the other is FP
        tp, fp, fn = pick.match([det(12, 10, 32, 50, .5), det(10, 10, 30, 50, .9)], GT, .25)
        self.assertEqual((tp, fp, fn), (1, 1, 1))

    def test_iou_threshold_is_respected(self):
        box = det(10, 10, 30, 30, .9)  # IoU with gt[0] = 400/800 = 0.5 exactly
        self.assertEqual(pick.match([box], GT[:1], .25, iou_thr=0.5)[0], 1)
        self.assertEqual(pick.match([box], GT[:1], .25, iou_thr=0.6)[0], 0)

    def test_f1(self):
        self.assertAlmostEqual(pick.f1_score(2, 0, 0), 1.0)
        self.assertAlmostEqual(pick.f1_score(1, 1, 1), 0.5)
        self.assertAlmostEqual(pick.f1_score(0, 3, 4), 0.0)
        self.assertEqual(pick.f1_score(0, 0, 0), 1.0)


class LabelTests(unittest.TestCase):
    def test_yolo_to_pixels_and_class_filter(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.txt"
            p.write_text("0 0.5 0.5 0.1 0.2\n1 0.25 0.25 0.5 0.5\n\nbad line\n")
            b = pick.read_gt(p, 200, 100)
            np.testing.assert_allclose(b[0], [90, 40, 110, 60])      # cx.5*200=100 +-10 ; cy.5*100=50 +-10
            np.testing.assert_allclose(b[1], [0, 0, 100, 50])
            self.assertEqual(len(pick.read_gt(p, 200, 100, {0})), 1)
            self.assertEqual(pick.count_gt(p), 2)
            self.assertEqual(pick.count_gt(p, {1}), 1)
            self.assertEqual(pick.count_gt(Path(d) / "missing.txt"), 0)


class DatasetHelperTests(unittest.TestCase):
    """Layout from the val.py logs: <root>/images/<ds>/test  <->  <root>/labels/<ds>/test, plus configs/<ds>.yaml."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        r = Path(self.tmp.name) / "sar_person"
        for split in ("train", "test"):
            (r / "images" / "heridal" / split).mkdir(parents=True)
            (r / "labels" / "heridal" / split).mkdir(parents=True)
        for n in ("a1", "a2"):
            (r / "images/heridal/test" / f"{n}.jpg").write_bytes(b"x")
            (r / "labels/heridal/test" / f"{n}.txt").write_text("0 .5 .5 .1 .1\n")
        (r / "images/heridal/train/t1.jpg").write_bytes(b"x")
        (r / "images/heridal/train/a2.jpg").write_bytes(b"x")          # same name as a test image
        (r / "configs").mkdir()
        (r / "configs/heridal.yaml").write_text(
            f"path: {r}\ntrain: images/heridal/train\nval: images/heridal/train\ntest: images/heridal/test\nnames: {{0: person}}\n")
        self.r = r

    def tearDown(self):
        self.tmp.cleanup()

    def test_yaml_test_split_resolves_and_lists_images(self):
        entries = pick.yaml_split_entries(self.r / "configs/heridal.yaml", "test")
        self.assertEqual(entries, [(self.r / "images/heridal/test").resolve()])
        self.assertEqual([p.name for p in pick.list_images(entries[0])], ["a1.jpg", "a2.jpg"])

    def test_missing_split_raises(self):
        (self.r / "configs/noval.yaml").write_text(f"path: {self.r}\ntrain: images/heridal/train\n")
        with self.assertRaises(KeyError):
            pick.yaml_split_entries(self.r / "configs/noval.yaml", "test")

    def test_label_path_follows_yolov5_rule(self):
        img = self.r / "images/heridal/test/a1.jpg"
        self.assertEqual(pick.label_path_for(img), self.r / "labels/heridal/test/a1.txt")
        self.assertTrue(pick.label_path_for(img).exists())

    def test_explicit_labels_dir_wins(self):
        img = self.r / "images/heridal/test/a1.jpg"
        self.assertEqual(pick.label_path_for(img, Path("/x")), Path("/x/a1.txt"))

    def test_only_last_images_component_is_replaced(self):
        img = Path("/data/images/proj/images/ds/test/z.jpg")
        self.assertEqual(pick.label_path_for(img), Path("/data/images/proj/labels/ds/test/z.txt"))

    def test_image_list_txt(self):
        lst = self.r / "list.txt"
        lst.write_text(f"{self.r}/images/heridal/test/a1.jpg\n\nnotes.md\n")
        self.assertEqual([p.name for p in pick.list_images(lst)], ["a1.jpg"])

    def test_exclude_from_other_models_yaml_dir_and_list(self):
        self.assertEqual(pick.stems_to_exclude([self.r / "configs/heridal.yaml"]), {"t1", "a2"})   # train+val
        self.assertEqual(pick.stems_to_exclude([self.r / "images/heridal/train"]), {"t1", "a2"})
        lst = self.r / "train.txt"
        lst.write_text(f"{self.r}/images/heridal/train/t1.jpg\n")
        self.assertEqual(pick.stems_to_exclude([lst]), {"t1"})


if __name__ == "__main__":
    unittest.main()
