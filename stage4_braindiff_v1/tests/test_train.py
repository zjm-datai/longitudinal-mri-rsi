import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from braindiff_rsi.temporal import LongitudinalCompressor
from braindiff_rsi.train import LABELS, TrainConfig, class_weights, train


class TrainingTests(unittest.TestCase):
    def test_lossless_bf16_feature_loader(self):
        from braindiff_rsi.train import _load_feature_pair
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bf16.npz'
            x = torch.tensor([[[1.25, -0.375], [0.0, 128.0]],
                              [[-1.0, 0.5], [2.0, -0.125]]], dtype=torch.bfloat16)
            bits = x.view(torch.int16).numpy().view(np.uint16)
            np.savez(path, features_bits=bits, valid=np.array([[True, False], [True, True]]))
            loaded, valid = _load_feature_pair(path)
            torch.testing.assert_close(loaded, x.float(), rtol=0, atol=0)
            self.assertEqual(valid.tolist(), [[True, False], [True, True]])

    def test_class_weights_balance_rarity(self):
        labels = ["new", "resolved", "increased", "decreased"] + ["stable"] * 3
        weights = class_weights(labels)
        self.assertEqual(weights.shape, (5,))
        self.assertGreater(float(weights[0]), float(weights[-1]))

    def test_engineering_step_updates_parameters(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for index, label in enumerate(LABELS):
                path = Path(tmp) / f"{index}.npz"
                rng = np.random.default_rng(index)
                np.savez(
                    path,
                    features=rng.normal(size=(2, 8, 12)).astype(np.float32),
                    valid=np.ones((2, 8), dtype=bool),
                )
                rows.append({
                    "path": str(path),
                    "label": label,
                    "case_id": f"c{index}",
                    "patient_uid": f"p{index}",
                    "partition": "train",
                })
            kwargs = dict(feature_dim=12, hidden_dim=8, grid_shape=(2, 2, 2), spatial_bins=(2, 2, 2))
            initial = LongitudinalCompressor(mode="shared", **kwargs).state_dict()
            result = train(
                rows,
                mode="shared",
                config=TrainConfig(epochs=2, accumulation=2, max_steps=1, seed=17),
                model_kwargs=kwargs,
                device="cpu",
            )
            self.assertEqual(result["steps"], 1)
            self.assertTrue(np.isfinite(result["history"][0]["loss"]))
            self.assertTrue(any(
                not torch.equal(initial[name], result["model"].state_dict()[name])
                for name in initial
            ))

    def test_validation_rows_are_rejected(self):
        rows = [{
            "path": "unused.npz", "label": "stable",
            "case_id": "a", "patient_uid": "p", "partition": "validation",
        }]
        with self.assertRaises(ValueError):
            train(rows, mode="shared")


if __name__ == "__main__":
    unittest.main()
