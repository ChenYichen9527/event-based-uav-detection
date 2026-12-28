"""Check the four-frame example and the values printed in the README."""
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from evaluation.__main__ import from_predictions


class ExampleTest(unittest.TestCase):
    def test_readme_example(self):
        args = Namespace(input=Path(__file__).resolve().parents[1] / "examples/demo.jsonl",
                         method="demo", threshold=0.5, score_floor=0.0,
                         expect_frames=4, expect_gt=4)
        results, _ = from_predictions(args)
        result = results["demo"]["all"]
        summary = result["summary"]
        self.assertEqual((summary["tp"], summary["fp"], summary["fn"]), (3, 1, 1))
        self.assertEqual((summary["pd"], summary["fa"], summary["auc"]), (0.75, 0.25, 0.875))
        np.testing.assert_array_equal(result["auc_fa"], [0, 0, 0, .25, .25, .25, .5, 1])
        np.testing.assert_array_equal(result["auc_pd"], [0, .25, .5, .5, .75, 1, 1, 1])
