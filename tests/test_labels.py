import csv

from helpers import ProjectTest
from mri_exp.core import StopExperiment, read_rows
from mri_exp.labels import build_candidates, review_candidates


class LabelTests(ProjectTest):
    def _csv(self, relative, fields, rows):
        target = self.project.path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _sources(self):
        self._csv("data/sources/BrainTRACE/cohort/braintrace_cohort_patients_1778.csv", ["patient_uid"], [{"patient_uid": f"exclude{index}"} for index in range(1778)])
        self._csv("data/sources/BrainTRACE/cohort/braintrace_cohort_studies_7299.csv", ["study_uid"], [{"study_uid": f"exclude_study{index}"} for index in range(7299)])
        meta_fields = ["patient_uid", "study_uid", "series_id", "anon_study_date", "classified_modality", "acquisition_plane"]
        report_fields = ["study_uid", "report", "findings", "impression"]
        pairs = [
            ("p1", "a", "b", "The left frontal lesion has increased compared with January 1, 2020."),
            ("exclude0", "c", "d", "The right frontal lesion is stable compared with January 1, 2020."),
            ("p2", "e", "f", "The left frontal lesion is stable compared with January 1, 2020."),
        ]
        splits = []
        for shard in range(28):
            metadata, reports = [], []
            if shard in (0, 27):
                for patient, earlier, later, current in pairs:
                    study = earlier if shard == 0 else later
                    date = "2020-01-01" if shard == 0 else "2020-04-01"
                    splits.append({"patient_uid": patient, "study_uid": study, "split": "train" if patient != "p2" else "test"})
                    metadata.append({"patient_uid": patient, "study_uid": study, "series_id": "FLAIR-moving-AXIAL", "anon_study_date": date, "classified_modality": "FLAIR", "acquisition_plane": "AXIAL"})
                    report = "A left frontal lesion is present." if shard == 0 else current
                    reports.append({"study_uid": study, "report": report, "findings": report, "impression": ""})
            self._csv(f"data/sources/MR-RATE/metadata/batch{shard:02d}_metadata.csv", meta_fields, metadata)
            self._csv(f"data/sources/MR-RATE/reports/batch{shard:02d}_reports.csv", report_fields, reports)
        self._csv("data/sources/MR-RATE/splits.csv", ["patient_uid", "study_uid", "split"], splits)

    def test_cross_batch_pairing_excludes_benchmark_and_test_patients(self):
        self._sources()
        result = build_candidates(self.project)
        self.assertEqual(result["candidates"], 1)
        candidate = read_rows(self.project.path("data/private/candidates.jsonl"))[0]
        self.assertEqual(candidate["patient_uid"], "p1")
        self.assertEqual(candidate["batch_t0"], "batch00")
        self.assertEqual(candidate["batch_t1"], "batch27")
        self.assertEqual(candidate["status"], "candidate_only")
        self.assertFalse(self.project.path("data/private/selected_cases.jsonl").exists())

    def test_exact_comparison_confirmation_and_quoted_evidence_required(self):
        self._sources()
        build_candidates(self.project)
        candidate = read_rows(self.project.path("data/private/candidates.jsonl"))[0]
        decision = {"case_id": candidate["case_id"], "status": "accepted", "comparison_target_verified": False,
                    "single_lesion_verified": True, "brain_verified": True, "sequence_appropriate_verified": True,
                    "reviewer": "synthetic-test-reviewer", "comparison_basis": "explicit date", "finding": "lesion", "location": "left frontal lobe", "change": "increased",
                    "t0_evidence": candidate["prior_report"], "t1_evidence": candidate["current_report"]}
        self.project.write_rows("data/private/test_decisions.jsonl", [decision])
        with self.assertRaises(StopExperiment):
            review_candidates(self.project, self.project.path("data/private/test_decisions.jsonl"))
        decision["comparison_target_verified"] = True
        self.project.write_rows("data/private/test_decisions.jsonl", [decision], replace=True)
        result = review_candidates(self.project, self.project.path("data/private/test_decisions.jsonl"))
        self.assertEqual(result["accepted_pairs"], 1)
        self.assertEqual(result["development"], 1)
