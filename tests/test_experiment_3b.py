import json
import unittest

from mri_exp.experiment_3b import GUARD, VARIANT, _items, _paired, prompt_for


class ReportInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.report = "PRIOR REPORT PRIVATE FULL TEXT"
        self.item = {
            "condition": "guarded_report_complete",
            "interval_days": 90,
            "prior_report": self.report,
            "structured_hint": {
                "finding": "focal lesion",
                "location": "left frontal lobe",
            },
            "image_first_candidate": {
                "finding": "focal lesion",
                "location": "left frontal lobe",
                "change": "stable",
            },
        }

    def test_guarded_prompt_keeps_raw_report_and_guard(self):
        text = prompt_for(self.item)
        self.assertIn(self.report, text)
        self.assertIn(GUARD, text)

    def test_structured_hint_drops_raw_report_and_candidate_change(self):
        self.item["condition"] = "structured_hint_complete"
        text = prompt_for(self.item)
        self.assertNotIn(self.report, text)
        self.assertIn('"finding":"focal lesion"', text)
        self.assertIn('"location":"left frontal lobe"', text)
        locator = text.split("Baseline locator from the prior report:", 1)[1]
        self.assertNotIn("change", locator)
        self.assertNotIn("stable", locator)

    def test_structured_hint_wrong_patient_has_same_interface(self):
        self.item["condition"] = "structured_hint_complete"
        real = prompt_for(self.item)
        self.item["condition"] = "structured_hint_wrong_patient"
        wrong = prompt_for(self.item)
        self.assertEqual(real, wrong)
        self.assertNotIn(self.report, wrong)

    def test_image_first_verification_contains_candidate_and_report(self):
        self.item["condition"] = "image_first_verification"
        text = prompt_for(self.item)
        self.assertIn(self.report, text)
        self.assertIn('"change":"stable"', text)
        self.assertIn("Independently check", text)


class PairedTransitionTests(unittest.TestCase):
    def test_accounts_for_right_to_wrong_and_wrong_to_right(self):
        truth = [
            {"case_id": "a", "change": "stable"},
            {"case_id": "b", "change": "new"},
        ]
        before = [
            {
                "case_id": "a",
                "raw_output": json.dumps(
                    {"finding": "x", "location": "y", "change": "stable"}
                ),
            },
            {
                "case_id": "b",
                "raw_output": json.dumps(
                    {"finding": "x", "location": "y", "change": "stable"}
                ),
            },
        ]
        after = [
            {
                "case_id": "a",
                "raw_output": json.dumps(
                    {"finding": "x", "location": "y", "change": "decreased"}
                ),
            },
            {
                "case_id": "b",
                "raw_output": json.dumps(
                    {"finding": "x", "location": "y", "change": "new"}
                ),
            },
        ]
        result = _paired(before, after, truth)
        self.assertEqual(result["counts"]["before_only_right"], 1)
        self.assertEqual(result["counts"]["after_only_right"], 1)
        self.assertEqual(result["counts"]["agree"], 0)
        self.assertEqual(len(result["changed"]), 2)

    def test_invalid_output_is_counted_as_failed_agreement(self):
        truth = [{"case_id": "a", "change": "stable"}]
        before = [{"case_id": "a", "raw_output": "not json"}]
        after = [{"case_id": "a", "raw_output": "still not json"}]
        result = _paired(before, after, truth)
        self.assertEqual(result["counts"]["agree"], 1)
        self.assertEqual(result["counts"]["both_wrong_agree"], 1)
        self.assertEqual(len(result["changed"]), 0)


class InterfaceTaskTests(unittest.TestCase):
    @staticmethod
    def _row(case_id, patient_uid, layout, t1_hash):
        return {
            "case_id": case_id,
            "patient_uid": patient_uid,
            "study_t0": case_id + "-t0",
            "study_t1": case_id + "-t1",
            "interval_days": 90,
            "modality": "FLAIR",
            "partition": "validation",
            "prior_report": "private report for " + case_id,
            "render_variant": VARIANT,
            "layout_digest": layout,
            "structural_qc_passed": True,
            "qc_mode": "automatic_unverified",
            "images_t0": [case_id + "-t0.png"],
            "images_t1": [case_id + "-t1.png"],
            "sha256s_t0": [case_id + "-t0-hash"],
            "sha256s_t1": [t1_hash],
        }

    @staticmethod
    def _existing(rows):
        output = []
        for row in rows:
            for condition in ("no_image", "image_only"):
                output.append(
                    {
                        "arm": "corrected_lora",
                        "case_id": row["case_id"],
                        "condition": condition,
                        "raw_output": json.dumps(
                            {
                                "finding": "lesion-" + row["case_id"],
                                "location": "site-" + row["case_id"],
                                "change": "stable",
                            }
                        ),
                    }
                )
        return output

    def test_wrong_patient_donor_is_built_from_full_validation_cohort(self):
        rows = [
            self._row("a", "patient-a", "layout-x", "a-t1-hash"),
            self._row("b", "patient-b", "layout-x", "b-t1-hash"),
        ]
        tasks = _items(rows, self._existing(rows))
        self.assertEqual(len(tasks), 8)
        wrong = [
            item for item in tasks
            if item["condition"] == "structured_hint_wrong_patient"
        ]
        self.assertEqual(len(wrong), 2)
        for item in wrong:
            self.assertNotEqual(item["donor_case_id"], item["case_id"])
            self.assertEqual(item["image_hashes"][0], item["case_id"] + "-t0-hash")
            self.assertEqual(
                item["image_hashes"][1], item["donor_case_id"] + "-t1-hash"
            )
            self.assertNotIn("change", item["structured_hint"])


if __name__ == "__main__":
    unittest.main()
