import copy
import hashlib
import json
import subprocess
from unittest.mock import MagicMock, patch

from helpers import ProjectTest
from mri_exp.core import StopExperiment, read_json, read_rows
from mri_exp.render import public_manifest_path, render_variant_digest
from mri_exp.vllm_backend import VLLMServer, gpu_check, owned_gpu_pids


POLICY = {"review_mode": "automatic_unverified", "gpu_mode": "shared_explicit", "gpu_index": 0,
          "min_device_free_mib": 8192, "max_experiment_mib": 24576}


class SharedGPUTests(ProjectTest):
    def setUp(self):
        super().setUp()
        self.project.config["execution_policy"] = copy.deepcopy(POLICY)

    def test_sharing_requires_exact_card_and_memory_reserve(self):
        inventory = [{"index": 0, "uuid": "GPU-zero", "total_mib": 46068, "free_mib": 33230, "pids": ["other"], "utilization_gpu": 20}]
        with patch("mri_exp.vllm_backend._gpu_inventory", return_value=inventory):
            self.assertEqual(gpu_check(self.project, "0")["uuid"], "GPU-zero")
            for gpu in ("auto", "1"):
                with self.assertRaises(StopExperiment):
                    gpu_check(self.project, gpu)
            inventory[0]["free_mib"] = 10000
            with self.assertRaises(StopExperiment):
                gpu_check(self.project, "0")

    def test_workers_are_identified_by_group_not_by_new_pid(self):
        with patch("mri_exp.vllm_backend.gpu_process_memory", return_value={"pids": ["100", "200", "201"]}), patch("mri_exp.vllm_backend.os.getpgid", create=True, side_effect=[99, 200, 200]):
            self.assertEqual(owned_gpu_pids(self.project, "GPU-zero", 200), ["200", "201"])

    def test_process_memory_excludes_existing_workload(self):
        server = VLLMServer(self.project, "GPU-zero", "test", ["100"])
        server.process = MagicMock(pid=200)
        inventory = [{"uuid": "GPU-zero", "total_mib": 46068, "free_mib": 14000}]
        with patch("mri_exp.vllm_backend.owned_gpu_pids", return_value=["201"]), patch("mri_exp.vllm_backend.gpu_process_memory", return_value={"used_mib": 18000}), patch("mri_exp.vllm_backend._gpu_inventory", return_value=inventory):
            self.assertEqual(server.sample_memory(), 18000)
            self.assertEqual(server.max_memory_mib, 18000)
            self.assertEqual(server.owned_pids, {"201"})
            inventory[0]["free_mib"] = 8000
            with self.assertRaises(StopExperiment):
                server.sample_memory()
            self.assertTrue(server.memory_limit_hit)

    def test_cleanup_accepts_existing_gpu_process(self):
        server = VLLMServer(self.project, "GPU-zero", "test", ["100"])
        server.process = MagicMock(pid=200)
        server.owned_pids = {"201"}
        with patch("mri_exp.vllm_backend.os.killpg", create=True, side_effect=ProcessLookupError), patch("mri_exp.vllm_backend._gpu_inventory", return_value=[{"uuid": "GPU-zero", "pids": ["100"]}]), patch("mri_exp.vllm_backend.owned_gpu_pids", return_value=[]):
            server.stop()
        self.assertTrue(server.gpu_processes_released)
        self.assertTrue(server.baseline_pids_survived)
        self.assertEqual(server.remaining_gpu_pids, ["100"])

    def test_cuda_probe_records_failure_without_starting_model(self):
        from mri_exp.vllm_backend import cuda_preflight
        snapshot = {"index": 0, "uuid": "GPU-zero"}
        completed = subprocess.CompletedProcess([], 1, "", "Error 101: invalid device ordinal")
        with patch("mri_exp.vllm_backend.backend_versions"), patch("mri_exp.vllm_backend.subprocess.run", return_value=completed) as probe:
            with self.assertRaisesRegex(StopExperiment, "CUDA initialization failed"):
                cuda_preflight(self.project, snapshot)
        self.assertEqual(probe.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-zero")
        receipt = read_json(self.project.path("state/cuda-preflight-gpu0.json"))
        self.assertFalse(receipt["passed"])
        self.assertIn("Error 101", receipt["stderr"])

    def test_cuda_probe_rejects_wrong_device_identity(self):
        from mri_exp.vllm_backend import cuda_preflight
        completed = subprocess.CompletedProcess([], 0, json.dumps({"device_count": 1, "uuid": "GPU-other", "name": "test"}), "")
        with patch("mri_exp.vllm_backend.backend_versions"), patch("mri_exp.vllm_backend.subprocess.run", return_value=completed):
            with self.assertRaisesRegex(StopExperiment, "identity"):
                cuda_preflight(self.project, {"index": 0, "uuid": "GPU-zero"})


class AutoQCTests(ProjectTest):
    def create_cases(self):
        labels, atlas, public, render = [], [], [], []
        raw = b"synthetic-nifti-placeholder"
        self.project.path("raw.nii").write_bytes(raw)
        self.project.path("image.png").write_bytes(b"synthetic-png-placeholder")
        layout = render_variant_digest(self.project, "axial8_mosaic")
        for index in range(12):
            identifier = str(index)
            label = {"case_id": identifier, "patient_uid": identifier, "study_t0": f"early{index}", "study_t1": f"late{index}", "date_t0": "2025-01-01", "date_t1": "2025-04-11", "interval_days": 100, "modality": "FLAIR", "series_t0": "flair0", "series_t1": "flair1", "sequence_metadata_t0": {"series_id": "flair0"}, "sequence_metadata_t1": {"series_id": "flair1"}, "prior_report": "prior evidence", "current_report": "current evidence", "t0_evidence": "prior evidence", "t1_evidence": "current evidence", "comparison_basis": "explicit baseline", "partition": "development", "change": ["new", "resolved", "increased", "decreased", "stable"][index % 5]}
            labels.append(label)
            atlas.append({**label, "path_t0": "raw.nii", "path_t1": "raw.nii"})
            row = {key: label[key] for key in ("case_id", "patient_uid", "study_t0", "study_t1", "interval_days", "modality", "partition", "prior_report")}
            row.update({"render_variant": "axial8_mosaic", "layout_digest": layout, "qc_approved": False})
            for phase in ("t0", "t1"):
                row["images_" + phase] = ["image.png"]
                row["sha256s_" + phase] = [hashlib.sha256(b"synthetic-png-placeholder").hexdigest()]
            public.append(row)
            render.append({"case_id": identifier, "render_variant": "axial8_mosaic", "resampled_t1": False, "header_t0": {"orientation": ["R", "A", "S"]}, "header_t1": {"orientation": ["R", "A", "S"]}, "source_sha256_t0": hashlib.sha256(raw).hexdigest(), "source_sha256_t1": hashlib.sha256(raw).hexdigest(), "slices_t0": [{"plane": "axial", "mm": 0, "voxel": 1, "positive_pixels": 1}], "slices_t1": [{"plane": "axial", "mm": 0, "voxel": 1, "positive_pixels": 1}]})
        self.project.write_rows("data/private/selected_cases.jsonl", labels)
        self.project.write_rows("data/private/atlas_cases.jsonl", atlas)
        self.project.write_rows(public_manifest_path("axial8_mosaic"), public)
        self.project.write_rows("data/private/render_qc_axial8_mosaic.jsonl", render)

    def test_auto_qc_does_not_create_human_or_visibility_approval(self):
        from mri_exp.auto_qc import run_auto_qc, check_auto_qc
        self.create_cases()
        image = MagicMock(width=280, height=280)
        with patch("PIL.Image.open") as opened:
            opened.return_value.__enter__.return_value = image
            result = run_auto_qc(self.project, "axial8_mosaic")
        self.assertTrue(result["all_structural_checks_passed"])
        rows = read_rows(self.project.path(public_manifest_path("axial8_mosaic")))
        self.assertTrue(all(not row["qc_approved"] for row in rows))
        self.assertTrue(all(row["structural_qc_passed"] for row in rows))
        receipt = check_auto_qc(self.project, "axial8_mosaic", rows)
        self.assertEqual(receipt["coverage"], "unverified")
        self.assertEqual(receipt["change_judgeable"], "unverified")
        self.assertFalse(self.project.path("data/private/image_reviews_axial8_mosaic.jsonl").exists())
        rows[0]["prior_report"] = "modified"
        with self.assertRaises(StopExperiment):
            check_auto_qc(self.project, "axial8_mosaic", rows)

    def test_partial_empty_planes_are_visible_warnings_but_empty_timepoints_fail(self):
        from mri_exp.auto_qc import run_auto_qc
        self.create_cases()
        path = "data/private/render_qc_axial8_mosaic.jsonl"
        qc = read_rows(self.project.path(path))
        qc[0]["slices_t0"].append({"plane": "axial", "mm": 80, "voxel": 158, "positive_pixels": 0})
        qc[0]["slices_t1"].append({"plane": "axial", "mm": 80, "voxel": 158, "positive_pixels": 0})
        self.project.write_rows(path, qc, replace=True)
        with patch("PIL.Image.open") as opened:
            opened.return_value.__enter__.return_value = MagicMock(width=280, height=280)
            self.assertTrue(run_auto_qc(self.project, "axial8_mosaic")["all_structural_checks_passed"])
            receipt = read_json(self.project.path("state/auto-qc-axial8_mosaic.json"))
            self.assertEqual(receipt["empty_panel_case_count"], 1)
            qc[0]["slices_t0"][0]["positive_pixels"] = 0
            self.project.write_rows(path, qc, replace=True)
            self.assertFalse(run_auto_qc(self.project, "axial8_mosaic")["all_structural_checks_passed"])
