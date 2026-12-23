import unittest

import numpy as np

from braindiff_rsi.data import (
    GRID_SHAPE,
    N_TOKENS,
    TARGET_SHAPE,
    TOKEN_DIM,
    fixed_scale,
    prepare_volume,
    to_neurovfm_grid,
    tokenize_grid,
)


class PreprocessTests(unittest.TestCase):
    def test_robust_scale_uses_nonzero_foreground(self):
        values = np.array([0, 0, 1, 2, 3, 100], dtype=np.float32)
        scaled = fixed_scale(values)
        self.assertEqual(float(scaled.min()), 0.0)
        self.assertEqual(float(scaled.max()), 1.0)
        self.assertEqual(float(scaled[0]), 0.0)
        self.assertLess(float(scaled[-1]), 1.1)

    def test_grid_and_token_shapes_with_real_template_shape(self):
        # A low-memory asymmetric volume verifies axis permutation/cropping.
        volume = np.zeros(TARGET_SHAPE, dtype=np.float32)
        volume[10, 20, 30] = 1.0
        grid = to_neurovfm_grid(volume, ("R", "A", "S"))
        self.assertEqual(grid.shape, GRID_SHAPE)
        tokens, valid = tokenize_grid(grid)
        self.assertEqual(tokens.shape, (N_TOKENS, TOKEN_DIM))
        self.assertEqual(valid.shape, (N_TOKENS,))
        self.assertGreater(int(valid.sum()), 0)
        self.assertTrue(np.isfinite(tokens).all())

    def test_invalid_orientation_is_rejected(self):
        volume = np.zeros(TARGET_SHAPE, dtype=np.float32)
        with self.assertRaises(ValueError):
            to_neurovfm_grid(volume, ("L", "A", "S"))

    def test_prepare_volume_is_deterministic(self):
        volume = np.zeros(TARGET_SHAPE, dtype=np.float32)
        volume[10:20, 20:40, 30:50] = 1
        a, av = prepare_volume(volume, ("R", "A", "S"))
        b, bv = prepare_volume(volume, ("R", "A", "S"))
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(av, bv))


if __name__ == "__main__":
    unittest.main()
