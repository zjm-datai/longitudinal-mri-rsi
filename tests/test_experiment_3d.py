import unittest

from mri_exp.experiment_3d import extract_report_evidence, prompt_for


class EvidenceExtractionTests(unittest.TestCase):
    def test_selects_positive_lesion_and_location_sentence(self):
        report = (
            "Technique: axial FLAIR. No acute infarct was detected. "
            "A small gliotic focus is present in the left frontal white matter. "
            "The ventricles are normal."
        )
        evidence = extract_report_evidence(report)
        self.assertEqual(len(evidence["sentences"]), 1)
        self.assertIn("left frontal", evidence["sentences"][0])
        self.assertNotIn("No acute infarct", evidence["sentences"][0])

    def test_drops_negative_and_technical_sentences(self):
        report = (
            "Sagittal and axial T1-weighted sequences. "
            "No metastatic lesion was detected. "
            "A chronic lacunar infarct is present in the right thalamus."
        )
        evidence = extract_report_evidence(report)
        self.assertEqual(len(evidence["sentences"]), 1)
        self.assertIn("right thalamus", evidence["sentences"][0])

    def test_prompt_contains_only_selected_evidence_and_no_answer_label(self):
        evidence = {"sentences": ["A lesion is present in the left frontal lobe."]}
        prompt = prompt_for(evidence)
        self.assertIn("left frontal lobe", prompt)
        self.assertNotIn("new", prompt.lower().split("baseline report evidence snippet:", 1)[1])

    def test_multiple_candidates_are_limited_and_chronological(self):
        report = (
            "A lesion is present in the left frontal lobe. "
            "A second focus is present in the right temporal lobe. "
            "The ventricles are normal."
        )
        evidence = extract_report_evidence(report, max_sentences=2)
        self.assertEqual(len(evidence["sentences"]), 2)
        self.assertLess(evidence["candidate_indices"][0], evidence["candidate_indices"][1])


if __name__ == "__main__":
    unittest.main()
