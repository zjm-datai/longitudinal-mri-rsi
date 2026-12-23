import hashlib
import io
import json
import os
import shutil
import subprocess
from unittest.mock import patch

from helpers import ProjectTest
from mri_exp.core import StopExperiment, digest
from mri_exp.inference import response_fields, run_inference
from mri_exp.network import download, file_entry, tree
from mri_exp.vllm_backend import chat_payload, gpu_check, model_spec, server_command


class Response(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(data))}


class SafetyTests(ProjectTest):
    def test_hf_token_is_redacted_from_errors(self):
        with patch.dict(os.environ, {"HF_TOKEN": "hf_secret_value"}):
            message = StopExperiment("failed hf_secret_value")
            from mri_exp.core import redact
            self.assertNotIn("hf_secret_value", redact(message))

    def test_masked_upstream_digest_is_not_used_as_checksum(self):
        row = file_entry("repo", "revision", {"path": "file", "size": 1, "lfs": {"oid": "*" * 64}}, "table")
        self.assertIsNone(row["sha256"])

    def test_repository_tree_follows_bounded_pagination(self):
        first_url = "https://huggingface.co/api/datasets/repo/tree/revision/mri/batch22?limit=1000"
        next_url = first_url + "&cursor=next"
        first = Response(b'[{"path":"mri/batch22/first.zip","type":"file","size":1}]',
                         headers={"Link": f'<{next_url}>; rel="next"'})
        second = Response(b'[{"path":"mri/batch22/second.zip","type":"file","size":2}]')
        with patch("mri_exp.network.open_url", side_effect=[first, second]) as opened:
            rows = tree(self.project, "repo", "revision", "mri/batch22")
        self.assertEqual([row["path"] for row in rows], ["mri/batch22/first.zip", "mri/batch22/second.zip"])
        self.assertEqual(opened.call_count, 2)

    def test_path_escape_and_symlink_refused(self):
        with self.assertRaises(StopExperiment):
            self.project.path("../outside")
        try:
            (self.root / "link").symlink_to(self.root.parent, target_is_directory=True)
        except OSError:
            return
        with self.assertRaises(StopExperiment):
            self.project.path("link/anything")

    def test_disk_and_transfer_hard_limits(self):
        with self.assertRaises(StopExperiment):
            self.project.guard(20_000_000_000)
        with self.assertRaises(StopExperiment):
            self.project.reserve_download("oversized", 15_000_000_001)

    def test_free_disk_floor(self):
        with patch("mri_exp.core.shutil.disk_usage", return_value=shutil._ntuple_diskusage(10**12, 0, 49_000_000_000)):
            with self.assertRaises(StopExperiment):
                self.project.guard()

    def test_deletion_does_not_reset_download_total(self):
        with patch("mri_exp.network.open_url", return_value=Response(b"abcd")):
            path = download(self.project, "https://example.org/file", "data/file", 4, hashlib.sha256(b"abcd").hexdigest())
        path.unlink()
        self.assertEqual(self.project.accounting()["observed_bytes"], 4)
        self.assertEqual(self.project.accounting()["charged_bytes"], 4)

    def test_incomplete_transfer_releases_unused_reservation(self):
        self.project.write_json("state/downloads.json", {
            "charged_bytes": 0, "observed_bytes": 0, "attempts": []
        })
        index = self.project.reserve_download("partial", 100)
        self.project.finish_download(index, 25, False)
        state = self.project.accounting()
        self.assertEqual(state["charged_bytes"], 25)
        self.assertEqual(state["observed_bytes"], 25)
        self.assertEqual(state["attempts"][index]["reserved_bytes"], 25)

    def test_accounting_reconciliation_uses_observed_transfer(self):
        self.project.write_json("state/downloads.json", {
            "charged_bytes": 150, "observed_bytes": 100, "attempts": [
                {"label": "x", "reserved_bytes": 50, "observed_bytes": 50, "complete": False},
                {"label": "y", "reserved_bytes": 100, "observed_bytes": 50, "complete": False},
            ]
        })
        result = self.project.reconcile_accounting()
        self.assertEqual(result["charged_bytes"], 100)
        self.assertEqual(self.project.accounting()["attempts"][1]["reserved_bytes"], 50)

    def test_resume_and_checksum(self):
        path = self.project.path("data/file.part")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"ab")
        self.project.write_json("state/downloads.json", {"charged_bytes": 2, "observed_bytes": 2, "attempts": [
            {"label": "data/file", "reserved_bytes": 2, "observed_bytes": 2, "complete": False}
        ]})
        response = Response(b"cd", 206, {"Content-Length": "2", "Content-Range": "bytes 2-3/4"})
        with patch("mri_exp.network.open_url", return_value=response) as opened:
            completed = download(self.project, "https://example.org/file", "data/file", 4, hashlib.sha256(b"abcd").hexdigest())
            self.assertEqual(opened.call_args.kwargs["headers"], {"Range": "bytes=2-"})
        self.assertEqual(completed.read_bytes(), b"abcd")
        self.assertEqual(self.project.accounting()["charged_bytes"], 4)

    def test_server_ignoring_resume_does_not_redownload(self):
        path = self.project.path("file.part")
        path.write_bytes(b"ab")
        with patch("mri_exp.network.open_url", return_value=Response(b"abcd")):
            with self.assertRaises(StopExperiment):
                download(self.project, "https://example.org/file", "file", 4)
        self.assertEqual(path.read_bytes(), b"ab")

    def test_checksum_mismatch_never_becomes_complete(self):
        with patch("mri_exp.network.open_url", return_value=Response(b"bad")):
            with self.assertRaises(StopExperiment):
                download(self.project, "https://example.org/file", "bad", 3, "0" * 64)
        self.assertFalse(self.project.path("bad").exists())

    def test_gpu_requires_authorization_before_model_load(self):
        with patch("mri_exp.inference.check_backend") as checked:
            with self.assertRaises(StopExperiment):
                run_inference(self.project, "test", None, False)
        checked.assert_not_called()

    def test_occupied_gpu_is_rejected_even_if_free_memory_high(self):
        responses = [subprocess.CompletedProcess([], 0, "3, GPU-test, 49140, 48000, 0\n"),
                     subprocess.CompletedProcess([], 0, "GPU-test, 99999\n")]
        with patch("mri_exp.vllm_backend.subprocess.run", side_effect=responses):
            with self.assertRaises(StopExperiment):
                gpu_check(self.project, 3)

    def test_auto_gpu_selects_lowest_idle_eligible_device(self):
        responses = [
            subprocess.CompletedProcess([], 0, "2, GPU-busy, 46068, 45000, 1\n1, GPU-free, 46068, 45000, 0\n"),
            subprocess.CompletedProcess([], 0, "GPU-busy, 123\n"),
        ]
        with patch("mri_exp.vllm_backend.subprocess.run", side_effect=responses):
            selected = gpu_check(self.project, "auto")
        self.assertEqual(selected["uuid"], "GPU-free")

    def test_qwen35_vllm_command_and_non_thinking_payload(self):
        command = server_command(self.project, 18080)
        self.assertIn("/data/models/Qwen3.5-4B", command)
        self.assertIn("bfloat16", command)
        self.assertIn('{"image":2}', command)
        self.assertIn("--enforce-eager", command)
        payload = chat_payload(self.project, {}, [{"type": "text", "text": "x"}])
        self.assertEqual(payload["temperature"], 0)
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])

    def test_model_spec_requires_pinned_qwen35_vlm_architecture(self):
        model = self.root / "Qwen3.5-4B"
        model.mkdir()
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "vision_config": {"depth": 1},
            "image_token_id": 1,
        }
        (model / "config.json").write_text(json.dumps(config))
        self.project.config["model_path"] = str(model)
        with patch("mri_exp.vllm_backend.MODEL_PATH", model):
            spec = model_spec(self.project)
        self.assertEqual(spec["model_type"], "qwen3_5")
        self.assertEqual(len(spec["config_sha256"]), 64)

    def test_vllm_response_must_contain_text(self):
        result = response_fields({
            "choices": [{"message": {"content": '{"finding":"lesion","location":"left","change":"stable"}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })
        self.assertEqual(result["parsed"]["change"], "stable")
        with self.assertRaises(StopExperiment):
            response_fields({"choices": [{"message": {"content": None}}]})

    def test_resume_skips_existing_predictions_without_restarting_server(self):
        from mri_exp.render import render_variant_digest
        layout = render_variant_digest(self.project, "axial8_mosaic")
        public = [{
            "case_id": "case1", "patient_uid": "p1", "study_t0": "s0", "study_t1": "s1",
            "interval_days": 100, "modality": "FLAIR", "partition": "development",
            "prior_report": "prior", "images_t0": ["t0.png"], "images_t1": ["t1.png"],
            "sha256s_t0": ["0"], "sha256s_t1": ["1"], "qc_approved": True, "layout_digest": layout,
            "render_variant": "axial8_mosaic",
        }]
        self.project.write_rows("data/manifests/public_cases_axial8_mosaic.jsonl", public)
        model = {"path": "/data/models/Qwen3.5-4B", "config_sha256": "m" * 64}
        versions = {"torch": "2.13.0", "transformers": "5.20.2", "vllm": "0.31.0"}
        backend = {"kind": "vllm", "versions": versions, "model_config_sha256": model["config_sha256"]}
        self.project.write_json("results/resume/run.json", {
            "run_id": "resume", "case_ids": ["case1"], "conditions": ["complete"], "partition": "development",
            "render_variant": "axial8_mosaic", "protocol_digest": "protocol", "backend": backend, "public_manifest_digest": digest(public),
            "model": model, "gpu": {"uuid": "GPU-free"}, "status": "completed",
        })
        self.project.write_rows("results/resume/predictions.jsonl", [{
            "case_id": "case1", "condition": "complete", "raw_output": '{"finding":"lesion","location":"left","change":"stable"}',
        }])
        with patch("mri_exp.inference.protocol_digest", return_value="protocol"), \
                patch("mri_exp.inference.model_spec", return_value=model), \
                patch("mri_exp.inference.backend_versions", return_value=versions), \
                patch("mri_exp.input_budget.check_budget", return_value={"digest": "budget", "requests": []}), \
                patch("mri_exp.inference.gpu_check", return_value={"uuid": "GPU-free"}), \
                patch("mri_exp.inference.VLLMServer") as server:
            result = run_inference(self.project, "resume", "auto", True, resume=True)
        server.assert_not_called()
        self.assertEqual(result["status"], "completed")

    def test_duplicate_run_lock_rejected(self):
        with self.project.lock():
            with self.assertRaises(StopExperiment):
                with self.project.lock():
                    pass

    def test_stale_lock_can_be_recovered_but_live_lock_cannot(self):
        lock = self.project.path(".project-lock")
        self.project.write_json("state/test-lock.json", {"pid": 999999})
        lock.write_text('{"pid": 999999}')
        result = self.project.recover_stale_lock()
        self.assertEqual(result["status"], "removed_stale_lock")
        with self.project.lock():
            with self.assertRaises(StopExperiment):
                self.project.recover_stale_lock()
