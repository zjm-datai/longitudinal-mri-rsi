import copy
import json

from helpers import ProjectTest
from mri_exp.core import StopExperiment
from mri_exp.training import (
    build_balanced_epochs,
    canonical_target,
    multimodal_position_kwargs,
    mask_prompt_prefix,
    smoke_order,
    summarize_steps,
    target_text,
    validate_training_config,
)


class TrainingSafetyTests(ProjectTest):
    def training_config(self):
        return {
            "schema_version": 1,
            "project_root": str(self.project.root),
            "model_path": self.project.config["model_path"],
            "runtime": {"python": "unused", "shared_site_packages": str(self.project.root)},
            "resources": {
                "gpu_index": 0, "process_memory_fraction": 0.88,
                "minimum_device_free_mib": 4096, "maximum_temperature_c": 88,
            },
            "quantization": {"load_in_4bit": True, "compute_dtype": "bfloat16"},
            "lora": {
                "rank": 16, "alpha": 32, "freeze_visual": True,
                "target_modules_regex": ".*language_model.*q_proj$",
            },
            "profiles": {
                "smoke": {
                    "scope": "existing_development_overfit_smoke",
                    "max_optimizer_steps": 20,
                    "gradient_accumulation_steps": 1,
                }
            },
        }

    def test_target_is_strictly_three_fields_and_json_serializable(self):
        target = {"finding": "lesion", "location": "frontal", "change": "new", "extra": "secret"}
        value = canonical_target(target)
        self.assertEqual(set(value), {"finding", "location", "change"})
        self.assertEqual(json.loads(target_text(value))["change"], "new")
        with self.assertRaises(StopExperiment):
            canonical_target({"finding": "x", "location": "y", "change": "not-a-label"})

    def test_prompt_prefix_masking_protects_all_input_tokens(self):
        class TinyTensor:
            def __init__(self, values):
                self.values = values

            @property
            def shape(self):
                return (len(self.values), len(self.values[0]))

            def __getitem__(self, key):
                rows, columns = key
                if isinstance(rows, slice):
                    return TinyTensor([row[columns] for row in self.values[rows]])
                if isinstance(columns, slice):
                    return TinyTensor([[self.values[rows][columns]]])
                return self.values[rows][columns]

            def __setitem__(self, key, value):
                rows, columns = key
                if isinstance(rows, slice):
                    for row in self.values[rows]:
                        if isinstance(columns, slice):
                            for index in range(*columns.indices(len(row))):
                                row[index] = value
                        else:
                            row[columns] = value
                else:
                    self.values[rows][columns] = value

            def clone(self):
                return TinyTensor([list(row) for row in self.values])

            def __eq__(self, other):
                return TinyTensor([
                    [int(left == right) for left, right in zip(a, b)]
                    for a, b in zip(self.values, other.values)
                ])

            def all(self):
                return all(value for row in self.values for value in row)

            def __ne__(self, other):
                return TinyTensor([[int(value != other) for value in row] for row in self.values])

            def __iter__(self):
                return (value for row in self.values for value in row)

            def sum(self):
                return sum(self)

        prompt = TinyTensor([[1, 2, 3, 4]])
        full = TinyTensor([[1, 2, 3, 4, 9, 10]])
        labels, length = mask_prompt_prefix(prompt, full)
        self.assertEqual(length, 4)
        self.assertEqual(labels.values, [[-100, -100, -100, -100, 9, 10]])
        with self.assertRaises(StopExperiment):
            mask_prompt_prefix(prompt, TinyTensor([[1, 2, 99, 4, 9]]))

    def test_multimodal_training_requires_grid_and_token_types(self):
        grid, types = object(), object()
        self.assertEqual(
            multimodal_position_kwargs({"image_grid_thw": grid, "mm_token_type_ids": types}),
            {"image_grid_thw": grid, "mm_token_type_ids": types},
        )
        for missing in ("image_grid_thw", "mm_token_type_ids"):
            batch = {"image_grid_thw": grid, "mm_token_type_ids": types}
            batch[missing] = None
            with self.assertRaises(StopExperiment):
                multimodal_position_kwargs(batch)

    def test_smoke_order_is_seeded_cycles_and_step_count_exact(self):
        rows = [{"case_id": value} for value in ("c", "a", "b")]
        first = smoke_order(rows, 20, 7)
        second = smoke_order(rows, 20, 7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertEqual(set(first[:3]), {"a", "b", "c"})

    def test_summary_does_not_hide_missing_steps(self):
        result = summarize_steps([
            {"loss": 2.0, "elapsed_seconds": 1.5},
            {"loss": 1.0, "elapsed_seconds": 2.5},
        ])
        self.assertEqual(result["optimizer_steps_completed"], 2)
        self.assertEqual(result["mean_loss"], 1.5)
        self.assertEqual(result["total_step_seconds"], 4.0)
        with self.assertRaises(StopExperiment):
            summarize_steps([])

    def test_config_rejects_wider_training_scope(self):
        config = self.training_config()
        config["lora"]["target_modules_regex"] = ".*visual.*"
        # Bypass interpreter equality in the unit test and exercise the LoRA boundary.
        from unittest.mock import patch
        with patch("mri_exp.training.sys.executable", config["runtime"]["python"]):
            with self.assertRaises(StopExperiment):
                validate_training_config(self.project, config, "smoke")

    def test_balanced_pilot_epochs_include_each_class_twelve_times_and_are_reproducible(self):
        rows = []
        counts = {"new": 6, "resolved": 4, "increased": 10, "decreased": 12, "stable": 38}
        for change, count in counts.items():
            rows.extend({"case_id": f"{change}-{index}", "change": change} for index in range(count))
        first = build_balanced_epochs(rows, epochs=2, samples_per_class=12, seed=17)
        second = build_balanced_epochs(rows, epochs=2, samples_per_class=12, seed=17)
        self.assertEqual(first, second)
        self.assertEqual([len(epoch) for epoch in first], [60, 60])
        for epoch in first:
            observed = {}
            for case_id in epoch:
                change = case_id.split("-")[0]
                observed[change] = observed.get(change, 0) + 1
            self.assertEqual(observed, {name: 12 for name in counts})
