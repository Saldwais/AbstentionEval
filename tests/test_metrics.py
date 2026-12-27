import math
from pathlib import Path
import random
import tempfile
import unittest

from abstention_eval import Prediction, evaluate, load_predictions
from abstention_eval.metrics import wilson_interval


def p(identifier, confidence, correct):
    return Prediction(str(identifier), confidence, correct)


class InputTests(unittest.TestCase):
    def read(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text(text, encoding="utf-8")
            return load_predictions(path)

    def test_reordered_header_and_case(self):
        self.assertEqual(self.read("correct,id,confidence\nTRUE,a,1\n0,b,0"), [p("a", 1, True), p("b", 0, False)])

    def test_bom(self):
        self.assertEqual(self.read("\ufeffid,confidence,correct\nx,1,1"), [p("x", 1, True)])

    def test_bad_headers(self):
        for header in ("", "id,confidence", "id,id,correct", "id,confidence,correct,extra"):
            with self.subTest(header=header), self.assertRaises(ValueError):
                self.read(header + "\n")

    def test_empty_dataset(self):
        with self.assertRaisesRegex(ValueError, "no predictions"):
            self.read("id,confidence,correct\n")

    def test_missing_or_extra_columns(self):
        for row in ("a,1", "a,1,1,extra"):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "line 2"):
                self.read("id,confidence,correct\n" + row)

    def test_empty_id(self):
        with self.assertRaises(ValueError):
            self.read("id,confidence,correct\n ,0,0")

    def test_duplicate_trimmed_id(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.read("id,confidence,correct\na,0,0\n a ,1,1")

    def test_bad_labels(self):
        for raw in ("yes", "NaN", "0.5", ""):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "correct"):
                self.read(f"id,confidence,correct\na,0,{raw}")

    def test_bad_confidences(self):
        for raw in ("nan", "inf", "-inf", "1.001", "-0.001", "abc", ""):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.read(f"id,confidence,correct\na,{raw},1")

    def test_prediction_typechecks(self):
        for invalid in (("x", True, True), ("x", 1, 1), ("x", "1", True), (" ", .2, False), ("huge", 10**1000, True)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Prediction(*invalid)

    def test_duplicate_in_memory(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate([p("x", .5, False), p("x", 1, True)])

    def test_empty_in_memory(self):
        with self.assertRaises(ValueError):
            evaluate([])

    def test_invalid_record_in_memory(self):
        with self.assertRaises(ValueError):
            evaluate([{"id": 1}])

    def test_invalid_bins(self):
        for bins in (False, 0, -1, 1001, 1.5):
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                evaluate([p("a", 1, True)], bins=bins)

    def test_invalid_probability_parameters(self):
        for param in ("threshold", "target_risk", "min_coverage"):
            for value in (math.nan, math.inf, 1.1, -0.1, True, "0.5", 10**1000):
                with self.subTest(param=param, value=value), self.assertRaises(ValueError):
                    evaluate([p("a", 1, True)], **{param: value})

    def test_invalid_modes(self):
        for kwargs in ({"threshold": .3, "target_risk": .1}, {"min_coverage": .1}, {"conservative": True},
                       {"target_risk": .2, "conservative": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                evaluate([p("a", 1, True)], **kwargs)


class MetricTests(unittest.TestCase):
    def test_perfect_calibration(self):
        r = evaluate([p("a", 1, True), p("b", 0, False)])
        self.assertEqual(r["accuracy"], .5)
        self.assertEqual(r["mean_confidence"], .5)
        self.assertEqual(r["brier"], 0)
        self.assertEqual(r["ece"], 0)

    def test_confident_errors(self):
        r = evaluate([p("a", 1, False), p("b", 1, False)], bins=1)
        self.assertEqual(r["brier"], 1)
        self.assertEqual(r["ece"], 1)

    def test_known_numeric_metrics(self):
        r = evaluate([p("a", .8, True), p("b", .4, False)], bins=2)
        self.assertAlmostEqual(r["brier"], .1)
        self.assertAlmostEqual(r["ece"], .3)
        self.assertEqual(r["calibration_bins"][0]["count"], 1)

    def test_boundary_goes_right(self):
        r = evaluate([p("a", .5, True), p("b", 1, False), p("c", 0, True)], bins=2)
        self.assertEqual([b["count"] for b in r["calibration_bins"]], [1, 2])

    def test_decimal_edge_with_rounddown_multiplication(self):
        r = evaluate([p("edge", .58, True), p("previous", .57, False)], bins=50)
        self.assertEqual(r["calibration_bins"][28]["count"], 1)
        self.assertEqual(r["calibration_bins"][29]["count"], 1)
        self.assertAlmostEqual(r["ece"], (.42 + .57) / 2)

    def test_adjacent_float_edges(self):
        edge = 29 / 50
        below = math.nextafter(edge, 0.0)
        above = math.nextafter(edge, 1.0)
        r = evaluate([p("below", below, True), p("edge", edge, True),
                      p("above", above, False)], bins=50)
        self.assertEqual(r["calibration_bins"][28]["count"], 1)
        self.assertEqual(r["calibration_bins"][29]["count"], 2)
        self.assertEqual(r["calibration_bins"][29]["lower"], edge)

    def test_every_boundary_in_non_power_of_two_bins(self):
        for count in (3, 7, 25, 50, 97, 1000):
            with self.subTest(count=count):
                data = [p(i, i / count, True) for i in range(count + 1)]
                r = evaluate(data, bins=count)
                self.assertEqual([b["count"] for b in r["calibration_bins"]],
                                 [1] * (count - 1) + [2])

    def test_empty_bins_are_null(self):
        r = evaluate([p("a", 1, True)], bins=2)
        self.assertIsNone(r["calibration_bins"][0]["accuracy"])
        self.assertIsNone(r["calibration_bins"][0]["mean_confidence"])

    def test_curve_starts_at_abstain_all(self):
        point = evaluate([p("a", 1, True)])["risk_coverage_curve"][0]
        self.assertEqual(point["coverage"], 0)
        self.assertIsNone(point["threshold"])
        self.assertIsNone(point["risk"])
        self.assertIsNone(point["risk_wilson95"])

    def test_curve_ends_at_full_coverage(self):
        r = evaluate([p("a", .9, False), p("b", 0, True)])
        end = r["risk_coverage_curve"][-1]
        self.assertEqual(end["coverage"], 1)
        self.assertEqual(end["risk"], 1 - r["accuracy"])

    def test_ties_not_split_and_order_invariant(self):
        data = [p("a", .8, False), p("b", .8, True), p("c", .6, True)]
        a, b = evaluate(data), evaluate(reversed(data))
        self.assertEqual(a["risk_coverage_curve"], b["risk_coverage_curve"])
        self.assertEqual([p["answered"] for p in a["risk_coverage_curve"]], [0, 2, 3])
        self.assertAlmostEqual(a["aurc_tie_grouped"], (2/3)*.5 + (1/3)*(1/3))

    def test_aurc_perfect_order(self):
        self.assertAlmostEqual(evaluate([p("a", .9, True), p("b", .3, False)])["aurc_tie_grouped"], .25)

    def test_aurc_reversed_order(self):
        self.assertAlmostEqual(evaluate([p("a", .1, True), p("b", .9, False)])["aurc_tie_grouped"], .75)

    def test_aurc_all_wrong(self):
        self.assertEqual(evaluate([p("a", .3, False), p("b", .9, False)])["aurc_tie_grouped"], 1)

    def test_threshold_inclusive(self):
        r = evaluate([p("a", .9, True), p("b", .8, False)], threshold=.9)
        self.assertEqual(r["policy"]["point"]["answered"], 1)
        self.assertEqual(r["policy"]["point"]["risk"], 0)

    def test_threshold_abstain_all(self):
        r = evaluate([p("a", .99, True)], threshold=1)
        self.assertIsNone(r["policy"]["point"]["risk"])
        self.assertEqual(r["policy"]["point"]["abstained"], 1)

    def test_threshold_zero_full_coverage(self):
        r = evaluate([p("a", 0, False)], threshold=0)
        self.assertEqual(r["policy"]["point"]["coverage"], 1)

    def test_target_max_coverage_nonmonotonic(self):
        data = [p("a", 1, False), p("b", .9, True), p("c", .8, True)]
        r = evaluate(data, target_risk=.35)
        self.assertEqual(r["policy"]["point"]["threshold"], .8)
        self.assertTrue(r["policy"]["constraint_met"])

    def test_target_no_eligible(self):
        r = evaluate([p("a", 1, True), p("b", .9, False)], target_risk=.1, min_coverage=.75)
        self.assertEqual(r["policy"]["point"]["answered"], 0)
        self.assertFalse(r["policy"]["constraint_met"])

    def test_conservative_small_sample_rejected(self):
        r = evaluate([p("a", 1, True)] * 1, target_risk=.1, conservative=True)
        self.assertFalse(r["policy"]["constraint_met"])

    def test_conservative_large_sample_accepted(self):
        r = evaluate([p(i, 1, True) for i in range(100)], target_risk=.1, conservative=True)
        self.assertTrue(r["policy"]["constraint_met"])

    def test_wilson_zero_count(self):
        self.assertIsNone(wilson_interval(0, 0))

    def test_wilson_known_values(self):
        self.assertAlmostEqual(wilson_interval(0, 10)[1], .27753, places=4)
        self.assertAlmostEqual(wilson_interval(10, 10)[0], .72247, places=4)
        self.assertAlmostEqual(wilson_interval(5, 10)[0], .23659, places=4)

    def test_randomized_curve_vs_direct_threshold(self):
        rng = random.Random(681)
        data = [p(i, rng.choice([0, .1, .5, .8, .95, 1]), bool(rng.randrange(2))) for i in range(200)]
        r = evaluate(data)
        for point in r["risk_coverage_curve"][1:]:
            direct = evaluate(data, threshold=point["threshold"])["policy"]["point"]
            self.assertEqual(point, direct)
        self.assertAlmostEqual(sum(b["count"] for b in r["calibration_bins"]), len(data))
        self.assertTrue(0 <= r["ece"] <= 1)
        self.assertTrue(0 <= r["aurc_tie_grouped"] <= 1)

    def test_validation_example(self):
        path = Path(__file__).parents[1] / "examples/validation.csv"
        r = evaluate(load_predictions(path), target_risk=.1)
        self.assertEqual(r["policy"]["point"]["threshold"], .9)
        self.assertEqual(r["policy"]["point"]["risk"], 0)
        self.assertEqual(r["policy"]["point"]["answered"], 4)

    def test_heldout_example(self):
        path = Path(__file__).parents[1] / "examples/heldout.csv"
        r = evaluate(load_predictions(path), threshold=.9)
        self.assertEqual(r["policy"]["point"]["risk"], .25)
        self.assertEqual(r["policy"]["point"]["answered"], 4)
