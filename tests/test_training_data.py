from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from helpers import ProjectTest
from mri_exp.core import StopExperiment, digest
from mri_exp.training_data import (
    CLASS_PRIORITY,
    HARD_REPORT_FLAGS,
    TrainingProject,
    clean_report_pool,
    select_training_candidates,
)


class TrainingDataTests(ProjectTest):
    def make_candidate(self, index, change):
        return {
            "case_id": f"c{index:03d}", "patient_uid": f"p{index:03d}",
            "study_t0": f"a{index}", "study_t1": f"b{index}",
            "date_t0": "2025-01-01", "date_t1": "2025-04-11", "interval_days": 100,
            "batch_t0": "batch00", "batch_t1": "batch01", "modality": "FLAIR",
            "series_t0": "s0", "series_t1": "s1",
            "sequence_metadata_t0": {"series_id": "s0"}, "sequence_metadata_t1": {"series_id": "s1"},
            "prior_report": "Prior MRI demonstrates one frontal lesion.",
            "current_report": f"Compared with prior MRI, the frontal lesion is {change}.",
            "suggested_evidence": [{"change": change, "text": f"Compared with prior MRI, the frontal lesion is {change}."}],
            "other_study_dates": ["2025-01-01", "2025-04-11"],
        }

    def test_hard_flags_and_existing_development_patients_are_excluded(self):
        existing = [{
            "case_id": "used", "patient_uid": "used-patient", "change": "stable",
        }]
        self.project.write_rows("data/private/selected_cases.jsonl", existing)
        candidates = [self.make_candidate(1, "new"), self.make_candidate(2, "stable")]
        candidates.append({**self.make_candidate(3, "stable"), "patient_uid": "used-patient", "case_id": "used"})
        self.project.write_rows("data/private/candidates.jsonl", candidates)
        with patch("mri_exp.training_data.evaluate_candidate", side_effect=lambda row: {
            **row, "shortlist_change": row["suggested_evidence"][0]["change"],
            "shortlist_flags": [], "shortlist_finding": "focal lesion", "shortlist_location": "left frontal lobe",
            "shortlist_evidence": [row["suggested_evidence"][0]["text"]], "shortlist_score": 100,
        }):
            clean = clean_report_pool(self.project)
        self.assertEqual({row["case_id"] for row in clean}, {"c001", "c002"})

    def test_selection_is_patient_disjoint_all_partitions_and_deterministic(self):
        rows = []
        order = ["resolved", "new", "increased", "decreased", "stable"]
        for index in range(100):
            change = order[index % 5] if index < 50 else "stable"
            row = self.make_candidate(index, change)
            raw = row["suggested_evidence"][0]
            row.update({
                "shortlist_change": change, "shortlist_finding": "focal lesion",
                "shortlist_location": "left frontal lobe", "shortlist_flags": [],
                "shortlist_score": 100 - index * 0.01, "shortlist_evidence": [raw["text"]],
            })
            rows.append(row)
        config = {
            "data": {
                "target_pairs": 100, "one_pair_per_patient": True, "seed": 17,
                "partition_fraction": {"train": 0.70, "validation": 0.15, "test": 0.15},
                "selection_policy": "test_only",
            }
        }
        with patch("mri_exp.training_data.clean_report_pool", return_value=rows):
            first = select_training_candidates(self.project, config)
            written_first = self.project.path("data/training/selected.jsonl").read_bytes()
            second = select_training_candidates(self.project, config)
            written_second = self.project.path("data/training/selected.jsonl").read_bytes()
        self.assertEqual(first, second)
        self.assertEqual(written_first, written_second)
        self.assertEqual(first["unique_patients"], 100)
        self.assertEqual(first["partitions"], {"train": 70, "validation": 15, "test": 15})
        self.assertEqual(set(first["counts"]), {"resolved", "new", "increased", "decreased", "stable"})
        rows = self.project.path("data/training/selected.jsonl").read_text().splitlines()
        self.assertEqual(len(rows), 100)

    def test_training_accounting_is_cumulative_and_separate(self):
        self.project.write_json("state/downloads.json", {
            "charged_bytes": 100, "observed_bytes": 100, "attempts": [],
        })
        config = {
            "data": {
                "transfer_limit_bytes": 500,
                "storage_limit_bytes": 20_000_000_000,
            }
        }
        training = TrainingProject(self.project.root, config, self.project.config)
        accounting = training.accounting()
        self.assertEqual(accounting["observed_bytes"], 100)
        self.assertEqual(accounting["prior_project_observed_bytes"], 100)
        self.assertEqual(self.project.accounting()["observed_bytes"], 100)
        self.assertEqual(training.download_limit, 500)
        index = training.reserve_download("api:test", 25)
        training.finish_download(index, 10, True)
        self.assertEqual(training.accounting()["observed_bytes"], 110)
        self.assertEqual(self.project.accounting()["observed_bytes"], 100)

    def test_two_stream_accounting_updates_are_serialized(self):
        self.project.write_json("state/downloads.json", {
            "charged_bytes": 0, "observed_bytes": 0, "attempts": [],
        })
        config = {"data": {"transfer_limit_bytes": 1000, "storage_limit_bytes": 20_000_000_000}}
        training = TrainingProject(self.project.root, config, self.project.config)

        def transfer(_):
            index = training.reserve_download("api:test", 25)
            training.finish_download(index, 10, True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(transfer, range(10)))
        state = training.accounting()
        self.assertEqual(state["observed_bytes"], 100)
        self.assertEqual(len(state["attempts"]), 10)
        self.assertTrue(all(row["complete"] for row in state["attempts"]))
