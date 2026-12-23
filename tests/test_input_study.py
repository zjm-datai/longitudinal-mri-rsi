import json
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from helpers import ProjectTest
from mri_exp.core import StopExperiment, digest, read_json
from mri_exp.inputs import QUESTION, SYSTEM_PROMPT
from mri_exp.render import public_manifest_path, render_variant_digest, runtime_project, review_images


class InputStudyTests(ProjectTest):
    def _inference_fixture(self, stack, raises=None):
        from mri_exp.inference import run_inference
        variant = "axial8_independent"
        case = {
            "case_id": "a", "patient_uid": "patient", "study_t0": "s0", "study_t1": "s1", "interval_days": 100,
            "modality": "FLAIR", "partition": "development", "prior_report": "synthetic prior report",
            "render_variant": variant, "layout_digest": render_variant_digest(self.project, variant), "qc_approved": False,
            "images_t0": [f"t0_{index}.png" for index in range(8)], "images_t1": [f"t1_{index}.png" for index in range(8)],
            "sha256s_t0": ["zero"] * 8, "sha256s_t1": ["one"] * 8,
        }
        self.project.write_rows(public_manifest_path(variant), [case])
        server = MagicMock()
        server.process.pid = 1234
        server.port = 12345
        server.process.poll.return_value = 0
        server.log_path = self.project.path("results/smoke/vllm-server.log")
        server.command = ["test"]
        server.max_memory_mib = 24000
        server.gpu_processes_released = True
        server.memory_limit_hit = False
        server.monitor_error = None
        server.chat.return_value = {"choices": [{"message": {"content": '{"finding":"lesion","location":"left","change":"new"}'}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 2000, "completion_tokens": 20}}
        server.chat.side_effect = raises
        replacements = {
            "mri_exp.inference.VLLMServer": {"return_value": server},
            "mri_exp.inference.model_spec": {"return_value": {"config_sha256": "model"}},
            "mri_exp.inference.backend_versions": {"return_value": {"vllm": "pinned"}},
            "mri_exp.inference.protocol_digest": {"return_value": "protocol"},
            "mri_exp.inference.gpu_check": {"return_value": {"uuid": "GPU-one", "index": 0}},
            "mri_exp.inference.gpu_memory_used": {"return_value": 24000},
            "mri_exp.inference.image_data_url": {"return_value": "data:image/png;base64,TEST"},
            "mri_exp.input_budget.check_budget": {"return_value": {"digest": "budget", "requests": []}},
        }
        for target, options in replacements.items():
            stack.enter_context(patch(target, **options))
        return server, run_inference, variant

    def test_real_request_builder_sends_16_images_and_records_cleanup(self):
        from mri_exp.inference import record_smoke
        with ExitStack() as stack:
            server, runner, variant = self._inference_fixture(stack)
            result = runner(self.project, "smoke", "auto", True, variant=variant, technical_smoke=True)
            self.assertEqual(result["status"], "completed")
            payload = server.chat.call_args.args[0]
            image_parts = [part for part in payload["messages"][1]["content"] if part["type"] == "image_url"]
            self.assertEqual(len(image_parts), 16)
            self.assertIn("synthetic prior report", str(payload))
            self.assertNotIn("coverage", str(payload))
            self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
            server.stop.assert_called_once()
            record_smoke(self.project, "smoke", "technical")
        self.assertTrue(self.project.path(f"state/smoke-approved-{variant}.json").exists())
        self.assertFalse(self.project.path("state/smoke-approved.json").exists())

    def test_interrupted_request_still_cleans_owned_server(self):
        with ExitStack() as stack:
            server, runner, variant = self._inference_fixture(stack, KeyboardInterrupt())
            with self.assertRaises(KeyboardInterrupt):
                runner(self.project, "smoke", "auto", True, variant=variant, technical_smoke=True)
            server.stop.assert_called_once()
        run = read_json(self.project.path("results/smoke/run.json"))
        self.assertEqual(run["status"], "failed")
        self.assertTrue(run["gpu_processes_released"])

    def test_single_gpu_limits_preserved_for_each_representation(self):
        mosaic = runtime_project(self.project, "axial8_mosaic")
        independent = runtime_project(self.project, "axial8_independent")
        self.assertEqual(mosaic.config["backend"]["image_limit"], 2)
        self.assertEqual(independent.config["backend"]["image_limit"], 16)
        self.assertEqual(independent.config["backend"]["max_model_len"], 8192)
        self.assertEqual(self.project.config["backend"]["image_limit"], 2)
        self.assertEqual(independent.config["gpu_memory_limit_gib"], 28)

    def test_review_for_different_layout_rejected(self):
        variant = "axial8_mosaic"
        self.project.write_rows(public_manifest_path(variant), [{"case_id": "a", "layout_digest": render_variant_digest(self.project, variant)}])
        self.project.write_rows("review.jsonl", [{"case_id": "a", "render_variant": variant, "layout_digest": "old"}])
        with self.assertRaisesRegex(StopExperiment, "exact rendered"):
            review_images(self.project, self.project.path("review.jsonl"), variant)

    def test_budget_ignores_review_flags_but_rejects_image_changes(self):
        from mri_exp.input_budget import budget_digest, check_budget
        cases = [{"case_id": "a", "images_t0": ["old.png"], "qc_approved": False}]
        with patch("mri_exp.input_budget.protocol_digest", return_value="protocol"):
            receipt = {"digest": budget_digest(self.project, cases, "axial8_mosaic"), "all_inputs_fit": True}
            self.project.write_json("state/input-budget-axial8_mosaic.json", receipt)
            reviewed = [{**cases[0], "qc_approved": True, "qc_review_digest": "review"}]
            check_budget(self.project, reviewed, "axial8_mosaic")
            with self.assertRaises(StopExperiment):
                check_budget(self.project, [{**reviewed[0], "images_t0": ["different.png"]}], "axial8_mosaic")

    def test_viewer_allowlist_does_not_expose_project_files(self):
        from mri_exp.review_server import review_allowlist
        self.project.write_rows(public_manifest_path("axial8_mosaic"), [{"images_t0": ["data/rendered/t0.png"], "images_t1": ["data/rendered/t1.png"]}])
        allowed = review_allowlist(self.project, ["axial8_mosaic"])
        self.assertIn("/data/rendered/t0.png", allowed)
        self.assertNotIn("/experiment.json", allowed)
        self.assertNotIn("/data/private/selected_cases.jsonl", allowed)
        self.assertNotIn("/data/../experiment.json", allowed)

    def test_high_memory_stops_only_owned_process_group(self):
        from mri_exp.vllm_backend import VLLMServer
        server = VLLMServer(self.project, "GPU-one", "test")
        server.process = MagicMock(pid=1234)
        server.process.poll.return_value = None
        server.monitor_stop = MagicMock()
        server.monitor_stop.wait.return_value = False
        with patch("mri_exp.vllm_backend.gpu_memory_used", return_value=30 * 1024), patch("mri_exp.vllm_backend.os.killpg", create=True) as kill:
            server._watch_memory()
        self.assertTrue(server.memory_limit_hit)
        kill.assert_called_once()
        self.assertEqual(kill.call_args.args[0], 1234)

    def _make_run(self, run_id, variant, predictions):
        labels = [{"case_id": "a", "partition": "development", "change": "new", "finding": "lesion", "location": "left"}]
        if not self.project.path("data/private/selected_cases.jsonl").exists():
            self.project.write_rows("data/private/selected_cases.jsonl", labels)
        self.project.write_json(f"results/{run_id}/run.json", {
            "case_ids": ["a"], "partition": "development", "render_variant": variant, "conditions": ["complete"],
            "protocol_digest": variant, "model": {"config_sha256": "same"}, "backend": {"versions": "same"},
            "config": self.config, "prompts": [SYSTEM_PROMPT, QUESTION], "case_input_digest": "same",
            "review_snapshot": {}, "status": "completed", "gpu_processes_released": True, "max_observed_gpu_memory_mib": 24000,
        })
        self.project.write_rows(f"results/{run_id}/predictions.jsonl", predictions)

    def test_comparison_counts_missing_and_does_not_select_without_reviews(self):
        from mri_exp.comparison import compare_input_runs
        self._make_run("a", "axial8_mosaic", [])
        self._make_run("b", "axial16_mosaic", [{"case_id": "a", "condition": "complete", "raw_output": json.dumps({"finding": "lesion", "location": "left", "change": "new"})}])
        with patch("mri_exp.comparison._bootstrap_delta", return_value={"low": 0.2, "high": 0.2, "iterations": 100}):
            result = compare_input_runs(self.project, "comparison", ["a", "b"])
        self.assertEqual(result["ranking"], [])
        self.assertEqual(result["conclusive"], [])
        output = read_json(self.project.path("results/comparison/comparison.json"))
        self.assertEqual(output["runs"][0]["conditions"]["complete"]["missing"], 1)

    def test_comparison_rejects_different_models(self):
        from mri_exp.comparison import compare_input_runs
        self._make_run("a", "axial8_mosaic", [])
        self._make_run("b", "axial16_mosaic", [])
        changed = read_json(self.project.path("results/b/run.json"))
        changed["model"]["config_sha256"] = "different"
        self.project.write_json("results/b/run.json", changed)
        with self.assertRaisesRegex(StopExperiment, "share model"):
            compare_input_runs(self.project, "comparison", ["a", "b"])
