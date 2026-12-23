import unittest

import torch

from braindiff_rsi.temporal import LongitudinalCompressor, _balanced_bins, _bin_ids


class BinPartitionTests(unittest.TestCase):
    def test_documented_balanced_layout(self):
        self.assertEqual(_balanced_bins(12, 4), (3, 3, 3, 3))
        self.assertEqual(_balanced_bins(14, 4), (3, 4, 4, 3))
        ids = _bin_ids((12, 14, 12), (4, 4, 4))
        self.assertEqual(ids.shape, (2016,))
        self.assertEqual(set(ids.tolist()), set(range(64)))
        counts = torch.bincount(ids, minlength=64)
        self.assertEqual(counts.numel(), 64)
        self.assertEqual(int(counts.min()), 3 * 3 * 3)
        self.assertEqual(int(counts.max()), 3 * 4 * 3)
        self.assertEqual(int(counts.sum()), 2016)


class LongitudinalCompressorTests(unittest.TestCase):
    def test_same_parameter_count_for_all_modes(self):
        counts = {}
        for mode in ("independent", "shared", "shared_difference"):
            model = LongitudinalCompressor(mode=mode)
            counts[mode] = model.trainable_parameter_count()
        self.assertEqual(set(counts.values()), {66119})

    def test_output_shapes_and_gradients(self):
        torch.manual_seed(17)
        for mode in ("independent", "shared", "shared_difference"):
            model = LongitudinalCompressor(
                feature_dim=12,
                hidden_dim=8,
                grid_shape=(2, 2, 2),
                spatial_bins=(2, 2, 2),
                mode=mode,
            )
            x = torch.randn(3, 2, 8, 12, requires_grad=True)
            output = model(x)
            self.assertEqual(output.logits.shape, (3, 5))
            self.assertEqual(output.time_embeddings.shape, (3, 8, 2, 8))
            self.assertEqual(output.difference_embedding.shape, (3, 8, 8))
            output.logits.sum().backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_time_swap_swaps_evidence_without_hard_coded_label(self):
        torch.manual_seed(29)
        for mode in ("independent", "shared", "shared_difference"):
            model = LongitudinalCompressor(
                feature_dim=12,
                hidden_dim=8,
                grid_shape=(2, 2, 2),
                spatial_bins=(2, 2, 2),
                mode=mode,
            )
            x = torch.randn(1, 2, 8, 12)
            original = model(x)
            swapped = model(x.flip(1))
            self.assertTrue(torch.allclose(original.time_embeddings[0, :, 0], swapped.time_embeddings[0, :, 1]))
            self.assertTrue(torch.allclose(original.time_embeddings[0, :, 1], swapped.time_embeddings[0, :, 0]))
            self.assertTrue(torch.allclose(original.difference_embedding, -swapped.difference_embedding))

    def test_invalid_bins_and_tokens_are_ignored(self):
        model = LongitudinalCompressor(
            feature_dim=12, hidden_dim=8, grid_shape=(2, 2, 2), spatial_bins=(2, 2, 2)
        )
        x = torch.randn(1, 2, 8, 12)
        valid = torch.ones(1, 2, 8, dtype=torch.bool)
        valid[:, :, :4] = False
        out = model(x, valid)
        self.assertEqual(int(out.valid_bins.sum()), 4)
        with self.assertRaises(ValueError):
            model(x, torch.zeros_like(valid))

    def test_unpaired_tokens_do_not_enter_comparison(self):
        model = LongitudinalCompressor(
            feature_dim=12, hidden_dim=8, grid_shape=(2, 2, 2), spatial_bins=(2, 2, 2)
        )
        x = torch.randn(1, 2, 8, 12)
        valid = torch.ones(1, 2, 8, dtype=torch.bool)
        valid[:, 0, 0] = False
        valid[:, 1, 7] = False
        baseline = model(x, valid)
        y = x.clone()
        y[0, 0, 0] += 100
        y[0, 1, 7] -= 100
        perturbed = model(y, valid)
        self.assertTrue(torch.allclose(baseline.logits, perturbed.logits))


if __name__ == "__main__":
    unittest.main()
