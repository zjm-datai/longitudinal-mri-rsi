import unittest

import torch

from braindiff_rsi.projection import EvidencePrefixProjector


class EvidenceProjectionTests(unittest.TestCase):
    def test_shape_mask_and_backward(self):
        torch.manual_seed(17)
        model = EvidencePrefixProjector(evidence_dim=12, decoder_dim=20, num_bins=8)
        evidence = torch.randn(3, 8, 2, 12, requires_grad=True)
        valid = torch.ones(3, 8, dtype=torch.bool)
        valid[:, 0] = False
        out, mask = model(evidence, valid)
        self.assertEqual(out.shape, (3, 16, 20))
        self.assertEqual(mask.shape, (3, 16))
        self.assertFalse(bool(mask[0, :2].any()))
        self.assertTrue(bool(mask[0, 2:].all()))
        out.sum().backward()
        self.assertIsNotNone(evidence.grad)
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_invalid_bin_content_has_no_effect(self):
        model = EvidencePrefixProjector(evidence_dim=12, decoder_dim=20, num_bins=8)
        evidence = torch.randn(1, 8, 2, 12)
        valid = torch.ones(1, 8, dtype=torch.bool)
        valid[:, 3] = False
        first, _ = model(evidence, valid)
        changed = evidence.clone()
        changed[:, 3] += 100
        second, _ = model(changed, valid)
        self.assertTrue(torch.equal(first, second))

    def test_rejects_wrong_decoder_width_without_silent_projection(self):
        with self.assertRaises(ValueError):
            EvidencePrefixProjector(evidence_dim=8, decoder_dim=0, num_bins=4)


if __name__ == "__main__":
    unittest.main()
