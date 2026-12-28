"""Independent edge-case and brute-force checks; no model/GPU needed."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from evaluation import Evaluator, evaluate_scores, match_centers, PROTOCOL
from evaluation.standard_detection import save_report


def boxes(centers):
    xy = np.asarray(centers, dtype=float).reshape(-1, 2)
    return np.c_[xy - 1, xy + 1]


def brute_area(g, f, frames):
    """Enumerate each threshold and integrate each clipped segment by hand."""
    thresholds = [np.inf, *sorted(set([v for v in g if v >= 0] + list(f)), reverse=True)]
    points = [(sum(v >= t for v in f) / frames, sum(v >= t for v in g) / len(g))
              for t in thresholds]
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        if x0 >= 1:
            break
        right = min(1, x1)
        if right > x0:
            yr = y0 + (y1 - y0) * (right - x0) / (x1 - x0)
            area += (right - x0) * (y0 + yr) / 2
    if points[-1][0] < 1:
        area += (1 - points[-1][0]) * points[-1][1]
    return area


def brute_frame(box, score, gt, threshold):
    """Threshold and re-match from scratch, independent of score-cache API."""
    rank = sorted(range(len(score)), key=lambda i: (-score[i], i))[:100]
    unused = set(range(len(gt)))
    tp = fp = 0
    for i in rank:
        if score[i] < threshold:
            continue
        center = (box[i, :2] + box[i, 2:]) / 2
        choices = [(float(np.linalg.norm(center - gt[j])), j) for j in unused]
        nearest = min(choices) if choices else (np.inf, -1)
        if nearest[0] <= 5:
            unused.remove(nearest[1])
            tp += 1
        else:
            fp += 1
    return tp, fp


class StandardMetricTests(unittest.TestCase):
    def test_all_false_boxes_not_events(self):
        e = Evaluator()
        e.add_frame("a", 1, boxes([[10, 10], [50, 50], [60, 60], [70, 70]]),
                    [.9, .8, .7, .6], [[10, 10]])
        e.add_frame("a", 2, [], [], [])
        s = e.finish()["all"]["summary"]
        self.assertEqual((s["tp"], s["fp"], s["frames"], s["pd"], s["fa"]), (1, 3, 2, 1., 1.5))

    def test_boundary_and_duplicates(self):
        order, assigned = match_centers(boxes([[3, 4], [0, 0], [5.00000001, 0]]),
                                        [.9, .8, .7], [[0, 0]])
        np.testing.assert_array_equal(order, [0, 1, 2])
        np.testing.assert_array_equal(assigned, [0, -1, -1])
        _, assigned = match_centers(boxes([[5.00000001, 0]]), [.9], [[0, 0]])
        self.assertEqual(assigned[0], -1)

    def test_nearest_available_and_stable_ties(self):
        # Equidistant first prediction takes GT0; second must use next available GT1.
        order, assigned = match_centers(boxes([[1, 0], [0, 0], [0, 0]]),
                                        [.8, .8, .7], [[0, 0], [2, 0]])
        np.testing.assert_array_equal(order, [0, 1, 2])
        np.testing.assert_array_equal(assigned, [0, 1, -1])

    def test_top100_common_cap(self):
        e = Evaluator()
        e.add_frame("a", 1, boxes([[100, 100]] * 100 + [[0, 0]]),
                    [0.9] * 100 + [0.8], [[0, 0]])
        s = e.finish()["all"]["summary"]
        self.assertEqual((s["tp"], s["fp"], s["gt"]), (0, 100, 1))

    def test_unlabeled_vs_empty_negative(self):
        e = Evaluator()
        e.add_frame("a", 1, boxes([[0, 0]]), [.8], [[0, 0]])
        e.add_frame("a", 2, boxes([[100, 100]]), [.8], [])
        e.add_frame("a", 3, None, None, None, evaluated=False)
        s = e.finish()["all"]["summary"]
        self.assertEqual((s["frames"], s["gt"], s["fp"], e.skipped_unlabeled), (2, 1, 1, 1))

    def test_duplicate_frame_and_atomic_validation(self):
        e = Evaluator()
        with self.assertRaises(ValueError):
            e.add_frame("a", 1, [[1, 1, 0, 0]], [.8], [[0, 0]])
        e.add_frame("a", 1, [], [], [[0, 0]])
        with self.assertRaises(ValueError):
            e.add_frame("a", "1", [], [], [[0, 0]])
        with self.assertRaises(ValueError):
            e.add_frame("a", 2, [], [], [], evaluated="false")

    def test_missed_gt_stays_in_denominator(self):
        s = evaluate_scores([.9, -1, -1], [], 3)["summary"]
        self.assertAlmostEqual(s["pd"], 1 / 3)
        self.assertAlmostEqual(s["auc"], 1 / 3)
        self.assertEqual(s["fn"], 2)

    def test_ties_enter_together_and_linear_boundary(self):
        r = evaluate_scores([.8], [.8, .8], 1)
        self.assertEqual(len(r["thresholds"]), 2)
        np.testing.assert_array_equal(r["fp"], [0, 2])
        # Segment (0,0)->(2,1), clipped at (1,.5): triangle area .25.
        self.assertAlmostEqual(r["summary"]["auc"], .25)
        np.testing.assert_array_equal(r["auc_fa"], [0, 1])
        np.testing.assert_array_equal(r["auc_pd"], [0, .5])

    def test_vertical_points_at_one(self):
        r = evaluate_scores([.8], [.9], 1)
        # No horizontal contribution before Fa=1. Later vertical rise has zero area.
        np.testing.assert_array_equal(r["fa"], [0, 1, 1])
        self.assertEqual(r["summary"]["auc"], 0.)
        self.assertTrue(r["summary"]["auc_endpoint_is_working_point"])

    def test_horizontal_tail_no_forced_recall_one(self):
        r = evaluate_scores([.9, -1], [.8], 10)
        self.assertTrue(r["summary"]["horizontal_tail_to_one"])
        self.assertFalse(r["summary"]["auc_endpoint_is_working_point"])
        self.assertEqual(r["auc_fa"][-1], 1.)
        self.assertEqual(r["auc_pd"][-1], .5)
        self.assertAlmostEqual(r["summary"]["auc"], .5)

    def test_no_predictions(self):
        r = evaluate_scores([-1, -1], [], 5)
        self.assertEqual(r["summary"]["auc"], 0)
        self.assertEqual(r["summary"]["pd"], 0)

    def test_score_zero_is_not_missed(self):
        r = evaluate_scores([0., -1.], [], 3, threshold=0)
        self.assertEqual(r["summary"]["tp"], 1)
        self.assertEqual(r["summary"]["auc"], .5)

    def test_float32_nextafter_threshold(self):
        value = float(np.float32(.1))
        r = evaluate_scores([.9], np.array([value], np.float32), 1,
                            threshold=float(np.nextafter(value, np.inf)))
        self.assertEqual(r["summary"]["fp"], 0)

    def test_threshold_changes_working_point_only(self):
        a = evaluate_scores([.8, .2, -1], [.7, .1], 2, threshold=.5)
        b = evaluate_scores([.8, .2, -1], [.7, .1], 2, threshold=.9)
        self.assertEqual(a["summary"]["auc"], b["summary"]["auc"])
        self.assertNotEqual(a["summary"]["tp"], b["summary"]["tp"])
        np.testing.assert_array_equal(a["thresholds"], b["thresholds"])

    def test_pool_counts_not_video_average(self):
        e = Evaluator()
        e.add_frame("a", 0, boxes([[0, 0]]), [.9], [[0, 0]], scopes=["a"])
        e.add_frame("b", 0, [], [], [[0, 0], [20, 20], [40, 40]], scopes=["b"])
        result = e.finish()
        self.assertEqual(result["all"]["summary"]["pd"], .25)
        self.assertEqual(result["a"]["summary"]["pd"], 1)
        self.assertEqual(result["b"]["summary"]["pd"], 0)

    def test_invalid_values_fail_loudly(self):
        for g, f, frames in (([], [], 2), ([float("nan")], [], 2), ([-.1], [], 2),
                             ([.9], [1.1], 2), ([.9], [-1.], 2), ([.9], [], 0),
                             ([.9], [], 1.5), ([.9], [], True)):
            with self.subTest(g=g, f=f, frames=frames), self.assertRaises(ValueError):
                evaluate_scores(g, f, frames)
        for value in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                Evaluator(threshold=value)

    def test_random_auc_against_independent_brute(self):
        rng = np.random.default_rng(19)
        for case in range(200):
            g = rng.choice([-1., 0., .1, .5, .8, 1.], size=int(rng.integers(1, 25))).tolist()
            f = rng.choice([0., .1, .5, .8, 1.], size=int(rng.integers(0, 60))).tolist()
            frames = int(rng.integers(1, 80))
            r = evaluate_scores(g, f, frames)
            with self.subTest(case=case):
                self.assertAlmostEqual(r["summary"]["auc"], brute_area(g, f, frames), places=12)
                self.assertTrue(0 <= r["summary"]["auc"] <= 1)
                for th, tp, fp in zip(r["thresholds"], r["tp"], r["fp"]):
                    self.assertEqual(tp, sum(v >= th for v in g))
                    self.assertEqual(fp, sum(v >= th for v in f))

    def test_random_matching_prefix_consistency(self):
        rng = np.random.default_rng(71)
        for case in range(50):
            gt = rng.uniform(0, 30, size=(8, 2))
            box = boxes(rng.uniform(0, 30, size=(30, 2)))
            score = rng.choice([.1, .3, .5, .8], size=30)
            e = Evaluator()
            e.add_frame("a", 1, box, score, gt)
            r = e.finish()["all"]
            for th, tp, fp in zip(r["thresholds"], r["tp"], r["fp"]):
                with self.subTest(case=case, threshold=th):
                    self.assertEqual((tp, fp), brute_frame(box, score, gt, th))

    def test_saved_report_and_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix="_test_") as temp:
            output = Path(temp) / "report"
            r = evaluate_scores([.9, -1], [.8, .1], 2)
            save_report({"demo": {"all": r}}, output, metadata={"test": True}, plot=False)
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["protocol"]["auc_interval"], [0, 1])
            self.assertEqual(result["methods"]["demo"]["all"]["auc"], r["summary"]["auc"])
            with (output / "method00_scope00_roc.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["threshold"], "above_all_scores")
            with np.load(output / "curves.npz") as z:
                np.testing.assert_array_equal(z["method00_scope00_fa"], r["fa"])
            with self.assertRaises(FileExistsError):
                save_report({"demo": {"all": r}}, output, metadata={}, plot=False)

    def test_prediction_cli(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix="_test_") as temp:
            root = Path(temp)
            path = root / "pred.jsonl"
            item = dict(sequence="a", frame_id=1, image_size=[640, 1024], evaluated=True,
                        post_nms=True, gt_centers=[[10, 10]], boxes=[[9, 9, 11, 11]], scores=[.9])
            path.write_text(json.dumps(item) + "\n", encoding="utf-8")
            run = subprocess.run([sys.executable, "-m", "evaluation", "predictions", "--input", str(path),
                                  "--output", str(root / "output"), "--method", "demo", "--score-floor", "0",
                                  "--expect-frames", "1", "--expect-gt", "1", "--no-plot"],
                                 cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads((root / "output/results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["methods"]["demo"]["all"]["auc"], 1)


    def test_native_fred_cli_geometry(self):
        # Native FRED coordinates exceed ER-UAV width/height. Do not rescale.
        from argparse import Namespace
        from evaluation.__main__ import from_predictions
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix="_test_") as temp:
            path = Path(temp) / "fred.jsonl"
            item = dict(sequence="fred", frame_id=1, image_size=[720, 1280], evaluated=True,
                        post_nms=True, gt_centers=[[1200, 680]],
                        boxes=[[1202, 676, 1204, 678]], scores=[.9])
            path.write_text(json.dumps(item) + "\n", encoding="utf-8")
            args = Namespace(input=str(path), threshold=.5, expect_frames=1, expect_gt=1,
                             score_floor=.001, method="RVT")
            result, metadata = from_predictions(args)
            self.assertEqual(result["RVT"]["all"]["summary"]["tp"], 1)
            self.assertEqual(result["RVT"]["all"]["summary"]["auc"], 1)
            self.assertEqual(metadata["native_image_sizes_hw"], [[720, 1280]])
            for bad in ([0, 1280], [720, True], [720.0, 1280], [720], "720x1280"):
                item["image_size"] = bad
                path.write_text(json.dumps(item) + "\n", encoding="utf-8")
                with self.subTest(size=bad), self.assertRaises(ValueError):
                    from_predictions(args)


if __name__ == "__main__":
    unittest.main()
