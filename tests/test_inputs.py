import hashlib
import unittest

from helpers import ProjectTest
from mri_exp.core import StopExperiment
from mri_exp.inference import request_content
from mri_exp.inputs import build_items, model_content


CASES = [
    {
        "case_id": "a", "patient_uid": "p1", "study_t0": "s0", "study_t1": "s1",
        "interval_days": 100, "modality": "FLAIR", "images_t0": ["0.png"],
        "images_t1": ["1.png"], "prior_report": "prior", "partition": "development",
        "sha256s_t0": ["0"], "sha256s_t1": ["1"], "qc_approved": True, "layout_digest": "same",
        "render_variant": "axial8_mosaic",
    },
    {
        "case_id": "b", "patient_uid": "p2", "study_t0": "s2", "study_t1": "s3",
        "interval_days": 120, "modality": "FLAIR", "images_t0": ["2.png"],
        "images_t1": ["3.png"], "prior_report": "other", "partition": "development",
        "sha256s_t0": ["2"], "sha256s_t1": ["3"], "qc_approved": True, "layout_digest": "same",
        "render_variant": "axial8_mosaic",
    },
]


class InputTests(unittest.TestCase):
    def test_latest_only_uses_latest_image(self):
        item = next(build_items(CASES, "latest_only"))
        self.assertEqual(item["images"], ["1.png"])
        self.assertEqual(item["display_labels"], ["T1"])

    def test_time_swap_has_no_report(self):
        item = next(build_items(CASES, "time_swap", "axial8_mosaic"))
        self.assertFalse(item["include_prior"])
        self.assertEqual(item["images"], ["1.png", "0.png"])
        self.assertEqual(item["display_labels"], ["T0", "T1"])
        self.assertNotIn("prior_report", item)
        self.assertNotIn("Observed interval", str(model_content(item)))

    def test_wrong_patient_uses_other_patient(self):
        item = next(build_items(CASES, "wrong_patient", "axial8_mosaic"))
        self.assertEqual(item["images"], ["0.png", "3.png"])

    def test_independent_images_preserve_display_timepoint(self):
        case = {
            **CASES[0],
            "render_variant": "axial8_independent",
            "images_t0": ["t0-0.png", "t0-1.png"],
            "images_t1": ["t1-0.png", "t1-1.png"],
            "sha256s_t0": ["00", "01"],
            "sha256s_t1": ["10", "11"],
        }
        item = next(build_items([case], "complete", "axial8_independent"))
        self.assertEqual(item["images"], ["t0-0.png", "t0-1.png", "t1-0.png", "t1-1.png"])
        self.assertEqual(item["display_labels"], ["T0", "T0", "T1", "T1"])

    def test_public_input_has_no_target_label(self):
        item = next(build_items(CASES, "complete"))
        self.assertNotIn("change", item)
        self.assertNotIn("t1_evidence", item)

    def test_private_field_rejected_before_inference(self):
        with self.assertRaises(StopExperiment):
            list(build_items([{**CASES[0], "current_report": "secret"}], "complete"))
        with self.assertRaises(StopExperiment):
            list(build_items([{**CASES[0], "coverage": "visible"}], "complete"))

    def test_mixed_variant_and_inconsistent_lists_rejected(self):
        with self.assertRaises(StopExperiment):
            list(build_items(CASES, "complete", "axial8_independent"))
        with self.assertRaises(StopExperiment):
            list(build_items([{**CASES[0], "sha256s_t0": []}], "complete"))

    def test_donor_cannot_cross_partition_or_bypass_qc(self):
        for changed in ({"partition": "pilot"}, {"qc_approved": False}, {"modality": "T2w"}):
            item = next(build_items([CASES[0], {**CASES[1], **changed}], "wrong_patient"))
            self.assertEqual(item["error"], "no_same_sequence_different_patient_donor")


class RequestContentTests(ProjectTest):
    def test_two_reviewed_images_become_data_urls_without_private_answers(self):
        hashes = []
        self.project.path("rendered").mkdir()
        for name, payload in (("t0.png", b"t0-image"), ("t1.png", b"t1-image")):
            self.project.path("rendered/" + name).write_bytes(payload)
            hashes.append(hashlib.sha256(payload).hexdigest())
        item = {
            "case_id": "a", "patient_uid": "p1", "study_t0": "s0", "study_t1": "s1",
            "interval_days": 100, "modality": "FLAIR", "partition": "development", "condition": "complete",
            "images": ["rendered/t0.png", "rendered/t1.png"], "image_hashes": hashes,
            "display_labels": ["T0", "T1"], "include_prior": True, "prior_report": "A left lesion enlarged.",
        }
        content, text = request_content(self.project, item)
        images = [part for part in content if part["type"] == "image_url"]
        self.assertEqual(len(images), 2)
        self.assertTrue(all(part["image_url"]["url"].startswith("data:image/png;base64,") for part in images))
        self.assertIn("A left lesion enlarged.", text)
        self.assertNotIn("current_report", text)
        self.assertNotIn("ground_truth", text)


if __name__ == "__main__":
    unittest.main()
