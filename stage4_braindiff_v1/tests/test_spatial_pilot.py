import unittest

import torch

from braindiff_rsi.spatial_pilot import PackedCompressor, shuffled, fit, evaluate
from braindiff_rsi.temporal import MODES, LongitudinalCompressor
from braindiff_rsi.train import TrainConfig, LABELS


class SpatialPilotTests(unittest.TestCase):
    def test_packed_matches_reference(self):
        torch.manual_seed(12)
        x = torch.randn(2, 2016, 12)
        mask = torch.rand(2, 2016) > .3
        for mode in MODES:
            kw = dict(mode=mode, feature_dim=12, hidden_dim=8)
            a, b = LongitudinalCompressor(**kw), PackedCompressor(**kw)
            b.load_state_dict(a.state_dict(), strict=True)
            mask[0, a.bin_ids == 0] = False
            old, new = a(x, mask), b(x, mask)
            for name in vars(old):
                torch.testing.assert_close(getattr(old,name), getattr(new,name), rtol=2e-5, atol=1e-6)
            for out in (old, new):
                (out.logits.square().sum() + out.time_embeddings.square().mean()).backward()
            for pa, pb in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(pa.grad, pb.grad, rtol=2e-5, atol=1e-6)

    def test_shuffle_preserves_masks_and_marginals(self):
        x = torch.arange(24).reshape(2,12,1)
        valid = torch.ones(2,12,dtype=torch.bool)
        valid[0,3] = valid[1,6] = False
        y = shuffled(x, valid, 'case', 0)
        self.assertTrue(torch.equal(y,shuffled(x, valid, 'case', 0)))
        self.assertTrue(torch.equal(x[0],y[0]))
        self.assertTrue(torch.equal(x[1].flatten(), y[1].flatten().sort().values))
        self.assertTrue(torch.equal((y[1]!=x[1]).flatten(), valid.all(0)))

    def test_no_test_access_and_partial_group(self):
        rows = [dict(case_id=k,patient_uid=k,partition='train',change=k) for k in LABELS]
        cache = {k:(torch.randn(2,8,768),torch.ones(2,8,dtype=torch.bool)) for k in LABELS}
        cfg = TrainConfig(epochs=2)
        model, steps, history = fit(rows,cache,'latest_only',cfg,lambda:None)
        self.assertEqual((steps,len(history)),(4,2))
        for r in rows:
            r['partition']='validation'
        metrics,_ = evaluate(model,rows,cache,True)
        self.assertEqual(metrics['perm_changed'],0)
        self.assertIsNone(metrics['both_correct'])
        rows[0]['partition']='test'
        with self.assertRaises(ValueError):
            evaluate(model,rows,cache,True)
        with self.assertRaises(ValueError):
            fit(rows,cache,'latest_only',cfg,lambda:None)
