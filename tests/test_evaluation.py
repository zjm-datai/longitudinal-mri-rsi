import unittest

from mri_exp.evaluation import change_metrics, evaluate, parse_prediction


class EvaluationTests(unittest.TestCase):
    def test_parse_fenced_json(self):
        parsed = parse_prediction('```json\n{"finding":"lesion","location":"left frontal","change":"increased"}\n```')
        self.assertEqual(parsed["change"], "increased")

    def test_invalid_output_is_rejected(self):
        self.assertIsNone(parse_prediction('{"change":"worse"}'))
        self.assertIsNone(parse_prediction("not json"))

    def test_metrics_count_invalid_as_wrong(self):
        result = change_metrics(["new", "stable"], ["new", None])
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["confusion_matrix"]["stable"]["stable"], 0)

    def test_invalid_predictions_remain_in_class_denominator(self):
        result = change_metrics(["stable", "stable"], ["stable", None])
        self.assertEqual(result["per_class_recall"]["stable"], 0.5)
        self.assertEqual(result["confusion_matrix"]["stable"]["invalid_or_missing"], 1)

    def test_missing_predictions_are_not_dropped(self):
        labels = [{"case_id": "1", "change": "stable", "finding": "lesion", "location": "left", "partition": "pilot"}]
        result = evaluate([], labels)["partitions"]["pilot"]["complete"]
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["macro_f1"], 0)

    def test_duplicate_json_fields_and_trailing_text_rejected(self):
        self.assertIsNone(parse_prediction('{"finding":"lesion","location":"left","change":"new","change":"stable"}'))
        self.assertIsNone(parse_prediction('{"finding":"lesion","location":"left","change":"new"} extra'))

    def test_time_swap_reference_is_inverted(self):
        labels = [{"case_id": "1", "change": "new", "finding": "lesion", "location": "left", "partition": "pilot"}]
        rows = [{"case_id": "1", "condition": "time_swap", "raw_output": '{"finding":"lesion","location":"left","change":"resolved"}'}]
        result = evaluate(rows, labels, ("time_swap",))["partitions"]["pilot"]["time_swap"]
        self.assertEqual(result["accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
