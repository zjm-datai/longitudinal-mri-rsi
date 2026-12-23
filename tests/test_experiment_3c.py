import json
import unittest

from mri_exp.experiment_3c import (
    _choose_donors,
    gate_prompt,
    parse_extraction,
    parse_gate,
    solver_prompt,
    text_gate,
)


def card_json(**overrides):
    value = {
        "status": "eligible",
        "finding": "focal white matter lesion",
        "location": "left frontal lobe",
        "evidence_quote": "A focal white matter lesion is present in the left frontal lobe.",
    }
    value.update(overrides)
    return json.dumps(value)


class ExtractionGateTests(unittest.TestCase):
    def test_requires_exact_shape_and_verbatim_quote(self):
        card = parse_extraction(card_json())
        report = (
            "Current examination. A focal white matter lesion is present in the "
            "left frontal lobe."
        )
        decision = text_gate(card, report)
        self.assertTrue(decision["allowed"])
        self.assertEqual(decision["locator"]["location"], "left frontal lobe")
        self.assertFalse(
            text_gate(card, "Current examination. No focal lesion is seen.")["allowed"]
        )

    def test_rejects_change_language_and_ineligible_cards(self):
        card = parse_extraction(
            card_json(
                evidence_quote="The left frontal lesion is increased compared with prior."
            )
        )
        decision = text_gate(card, card["evidence_quote"])
        self.assertEqual(decision["reason"], "change_term_in_baseline_evidence")
        ineligible = parse_extraction(
            card_json(status="ineligible", finding="", location="", evidence_quote="")
        )
        self.assertEqual(text_gate(ineligible, "")["reason"], "extractor_ineligible")

    def test_invalid_json_and_missing_fields_are_rejected(self):
        self.assertIsNone(parse_extraction("not json"))
        self.assertIsNone(parse_extraction(
            json.dumps({
                "status": "eligible",
                "finding": "lesion",
                "location": "left frontal",
            })
        ))
        self.assertFalse(text_gate(None, "report")["allowed"])

    def test_eligible_card_requires_all_three_text_fields(self):
        self.assertIsNone(parse_extraction(card_json(location="")))
        self.assertIsNotNone(parse_extraction(card_json(status="uncertain",
            finding="", location="", evidence_quote="")))


class VisualGateTests(unittest.TestCase):
    def test_visual_verdict_is_strict_and_has_no_change_answer(self):
        value = {
            "verdict": "supported",
            "visible_finding": "focal lesion",
            "visible_location": "left frontal lobe",
            "reason": "visible in the left frontal region",
        }
        parsed = parse_gate(json.dumps(value))
        self.assertEqual(parsed["verdict"], "supported")
        self.assertNotIn("change", parsed)
        value["visible_location"] = ""
        self.assertIsNone(parse_gate(json.dumps(value)))

    def test_no_image_prompt_requires_uncertain(self):
        card = parse_extraction(card_json())
        prompt = gate_prompt(card, image_attached=False)
        self.assertIn("No image is attached", prompt)
        self.assertIn("Return uncertain", prompt)
        self.assertNotIn("Prior report (T0):", prompt)

    def test_solver_gets_locator_not_evidence_quote(self):
        card = parse_extraction(card_json())
        prompt = solver_prompt(90, card)
        self.assertIn('"finding":"focal white matter lesion"', prompt)
        self.assertIn('"location":"left frontal lobe"', prompt)
        self.assertNotIn("evidence_quote", prompt)
        self.assertNotIn(card["evidence_quote"], prompt)
        self.assertNotIn('"change":"', prompt.split("Accepted baseline locator:", 1)[1])


class DonorTests(unittest.TestCase):
    def test_donor_is_different_patient_and_deterministic(self):
        rows = [
            {"case_id": "a", "patient_uid": "pa"},
            {"case_id": "b", "patient_uid": "pb"},
            {"case_id": "c", "patient_uid": "pc"},
        ]
        allowed = {"a": {}, "b": {}}
        donors = _choose_donors(rows, allowed)
        self.assertEqual(donors["a"], "b")
        self.assertEqual(donors["b"], "a")
        self.assertEqual(donors["c"], "a")
        for row in rows:
            donor_id = donors[row["case_id"]]
            donor = next(item for item in rows if item["case_id"] == donor_id)
            self.assertNotEqual(row["patient_uid"], donor["patient_uid"])
        self.assertEqual(donors, _choose_donors(rows, allowed))


if __name__ == "__main__":
    unittest.main()
