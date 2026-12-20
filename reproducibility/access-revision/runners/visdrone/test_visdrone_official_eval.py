import tempfile
import unittest
from pathlib import Path

import numpy as np

from visdrone_official_eval import (
    calc_accuracy, drop_objects_in_ignored_regions, eval_res, evaluate,
    load_rows, matlab_round, prepare_records, voc_ap,
)


def row(x=10, y=10, w=10, h=10, score=1, category=1):
    return [x, y, w, h, score, category, -1, -1]


class EvaluatorTests(unittest.TestCase):
    def test_matlab_round_half_away_from_zero(self):
        np.testing.assert_array_equal(matlab_round([-1.5, -.5, .5, 1.5]), [-2, -1, 1, 2])

    def test_perfect_and_empty_predictions(self):
        gt = {"a": [row()]}
        perfect = evaluate(gt, {"a": [row(score=.8)]}, {"a": (100, 100)})
        self.assertEqual(perfect["metrics"]["AP"], 1)
        self.assertEqual(evaluate(gt, {}, {"a": (100, 100)})["metrics"]["AP"], 0)

    def test_ignore_filter_removes_predictions_not_just_gt(self):
        gt = [row(10, 10, 30, 30, category=0), row(60, 60)]
        det = [row(15, 15, score=.99), row(60, 60, score=.5)]
        g, d = drop_objects_in_ignored_regions(gt, det, 100, 100)
        self.assertEqual(len(g), 1)
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0, 0], 60)
        self.assertEqual(evaluate({"a": gt}, {"a": det}, {"a": (100,100)})["metrics"]["AP"], 1)

    def test_exact_half_ignored_is_dropped(self):
        gt = [row(1, 1, 5, 10, category=0), row(30, 30)]
        _, det = drop_objects_in_ignored_regions(gt, [row(1,1,10,10)], 100,100)
        self.assertEqual(len(det), 0)

    def test_gt_score_zero_is_inverted(self):
        gt, _ = prepare_records([row(score=0), row(30, 30, score=1)], [], 100,100)
        np.testing.assert_array_equal(gt[:,4], [1,0])

    def test_normal_preferred_over_ignore_and_duplicate_fp(self):
        gt = [[0,0,10,10,0], [0,0,20,20,1]]
        _, det = eval_res(gt, [[0,0,10,10,.9], [0,0,10,10,.8]], .5)
        np.testing.assert_array_equal(det[:,5], [1,-1])
        _, det = eval_res([[0,0,10,10,0]], [[0,0,10,10,.9], [0,0,10,10,.8]], .5)
        np.testing.assert_array_equal(det[:,5], [1,0])

    def test_last_gt_wins_equal_overlap_and_stable_det_tie(self):
        gt, det = eval_res([[0,0,10,10,0], [0,0,10,10,0]], [[0,0,10,10,.8]], .5)
        np.testing.assert_array_equal(gt[:,4], [0,1])
        self.assertEqual(det[0,5], 1)

    def test_literal_support_image_weighting(self):
        gt = {"a": [row(category=1)], "b": [row(category=1)], "c": [row(category=2)]}
        det = {"a": [row(score=.9)], "b": [row(score=.9)]}
        result = evaluate(gt, det, {key:(100,100) for key in gt})
        self.assertEqual(result["eval_class_indices_one_based_including_repetitions"], [1,1,2])
        self.assertAlmostEqual(result["metrics"]["AP"], 2/3)

    def test_global_detection_cap_not_per_class(self):
        gt = {"a": [row(category=1)]}
        det = {"a": [row(50,50,score=.99,category=2)]*500 + [row(score=.8)]}
        self.assertEqual(evaluate(gt,det,{"a":(100,100)})["metrics"]["AP"],0)

    def test_official_gt_denominator_includes_ignore(self):
        processed = np.array([row(score=0), row(30,30,score=1)])
        det = np.array([row(score=.9), row(30,30,score=.8)])
        self.assertAlmostEqual(calc_accuracy([processed],[det])["metrics"]["AP"],.5)

    def test_trailing_comma_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"x.txt"
            path.write_text("10,10,10,10,1,1,0,0,\n")
            self.assertEqual(load_rows(path).shape,(1,8))
            path.write_text("1,2,3\n")
            with self.assertRaises(ValueError): load_rows(path)

    def test_precision_envelope_integral(self):
        self.assertAlmostEqual(voc_ap([.5,.5,1],[1,.5,2/3]),5/6)


if __name__ == "__main__":
    unittest.main()
