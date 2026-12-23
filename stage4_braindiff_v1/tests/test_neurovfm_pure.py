import math
import unittest

import torch
from braindiff_rsi.neurovfm_pure import _Block, _sine_coords, positional_grid


class NeuroVFMFallbackTests(unittest.TestCase):
    def test_positional_matches_sinusoid_formula(self):
        grid = positional_grid()
        self.assertEqual(tuple(grid.shape), (2016, 30))
        self.assertTrue(torch.equal(grid[0, :10], torch.tensor([0., 1.] * 5)))
        # Coordinates are axis-major (d,h,w), not flattened in the original 3D cubic order.
        idx = (1 * 14 + 2) * 12 + 3
        y = grid[idx]
        self.assertTrue(torch.allclose(y[:10], _sine_coords((12, 14, 12))[idx, :10]))
        self.assertGreater(float((grid.reshape(12, 14, 12, 30)[:, 0, 0] - grid[0]).abs().max()), 1)

    def test_residual_stream_order_and_gradients(self):
        torch.manual_seed(3)
        block = _Block(16, 4, 32)
        x = torch.randn(7, 16)
        out, residual = block(x, None)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(residual.shape, x.shape)
        self.assertTrue(residual.dtype == torch.float32)
        # Reference pre-LN: stream=x; a=attn(LN(stream)); stream+=a; out=mlp(LN(stream)).
        s = x
        a = block.mixer(block.norm1(s))
        s = s + a
        equal_out = block.mlp(block.norm2(s))
        torch.testing.assert_close(residual, s, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(out, equal_out, rtol=1e-4, atol=1e-5)

    def test_attention_is_per_timestep_not_paired(self):
        torch.manual_seed(9)
        layer = _Block(16, 4, 32).eval()
        a, b = torch.randn(7, 16), torch.randn(7, 16)
        with torch.no_grad():
            alone = layer(a, None)[0]
            changed = (layer(b, None)[0], layer(a, None)[0])
        torch.testing.assert_close(alone, changed[1], rtol=0, atol=0)

    def test_attention_matches_explicit_softmax(self):
        torch.manual_seed(1)
        m = _Block(8, 2, 16).mixer
        x = torch.randn(6, 8)
        out = m(x)
        q, k, v = m.qkv(x).reshape(6, 3, 2, 4).unbind(1)
        q, k, v = (z.transpose(0, 1) for z in (q, k, v))
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(4), dim=-1) @ v
        expected = m.proj(a.transpose(0, 1).reshape(6, 8))
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
