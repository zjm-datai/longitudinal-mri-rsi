import unittest

from mri_exp.shortlist import evaluate_candidate, finding, location


def candidate(text, change="increased", modality="FLAIR", interval=180, prior="A left frontal lesion is present."):
    return {
        "case_id": "case", "patient_uid": "patient", "study_t0": "t0", "study_t1": "t1",
        "interval_days": interval, "batch_t0": "batch00", "batch_t1": "batch00", "modality": modality,
        "series_t0": "FLAIR-moving-AXIAL", "series_t1": "FLAIR-moving-AXIAL",
        "prior_report": prior, "current_report": text,
        "suggested_evidence": [{"change": change, "text": text}],
    }


class ShortlistTests(unittest.TestCase):
    def test_location_and_finding(self):
        self.assertEqual(location("The left frontal lobe lesion enlarged."), "left frontal lobe")
        self.assertEqual(finding("The left frontal enhancing lesion enlarged."), "enhancing lesion")

    def test_explicit_negation_is_rejected(self):
        row = evaluate_candidate(candidate("No new left frontal lesion is seen compared with prior imaging."))
        self.assertIn("negated_change_phrase", row["shortlist_flags"])

    def test_multifocal_evidence_is_rejected(self):
        row = evaluate_candidate(candidate("Multiple left frontal lesions increased compared with prior imaging."))
        self.assertIn("explicitly_multifocal", row["shortlist_flags"])

    def test_counted_metastases_and_twice_mentioned_lesions_are_rejected(self):
        row = evaluate_candidate(candidate("2 newly emerged right frontal metastases increased compared with prior imaging."))
        self.assertIn("explicitly_multifocal", row["shortlist_flags"])

    def test_extracranial_targets_are_flagged(self):
        row = evaluate_candidate(candidate("The left frontal scalp lesion decreased compared with prior imaging."))
        self.assertIn("non_parenchymal_target", row["shortlist_flags"])

    def test_leptomeningeal_and_postoperative_targets_are_rejected(self):
        leptomeningeal = evaluate_candidate(candidate("New left frontal leptomeningeal metastasis appeared compared with prior imaging."))
        self.assertIn("non_parenchymal_target", leptomeningeal["shortlist_flags"])
        postoperative = evaluate_candidate(candidate("The left frontal resection cavity decreased compared with prior imaging."))
        self.assertIn("non_focal_or_postoperative_target", postoperative["shortlist_flags"])

    def test_negated_new_lesion_with_intervening_words_is_rejected(self):
        row = evaluate_candidate(candidate("No prominent signal change suggestive of a new left frontal lesion was detected compared with prior imaging."))
        self.assertIn("negated_change_phrase", row["shortlist_flags"])

    def test_clear_flair_candidate_scores_high(self):
        row = evaluate_candidate(candidate("The left frontal FLAIR hyperintense lesion increased compared with prior imaging."))
        self.assertEqual(row["shortlist_change"], "increased")
        self.assertEqual(row["shortlist_location"], "left frontal lobe")
        self.assertGreater(row["shortlist_score"], 100)


if __name__ == "__main__":
    unittest.main()
