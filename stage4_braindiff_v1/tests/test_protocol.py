import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from braindiff_rsi.metrics import score, majority, INVERSE
from braindiff_rsi.train import LABELS, build_model, class_weights, weighted_loss, train, TrainConfig


class Protocol(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(case_id=k, patient_uid=k, partition='train', change=k, label=k)
                     for k in LABELS]

    def test_json_invalid_remains(self):
        result = score(self.rows, {'new':'{"finding":"a","location":"b","change":"new"}',
                                   'resolved':'{"change":"resolved"}'}, json_mode=True)
        self.assertAlmostEqual(result['macro_f1'], 0.2)
        self.assertEqual(result['balanced_accuracy'], 0.2)
        self.assertAlmostEqual(result['json_valid_rate'], 0.2)
        self.assertEqual(result['missing'], 3)
        self.assertEqual(result['invalid_including_missing'], 4)

    def test_inverse_not_accuracy(self):
        self.assertIsNone(score(self.rows, {}, {})['both_correct'])
        for r in self.rows:
            r['direction_swap_verified'] = True
        result = score(self.rows, INVERSE, {k:k for k in LABELS})
        self.assertEqual(result['inverse_consistency'], 1.)
        self.assertEqual(result['both_correct'], 0)
        self.assertEqual(result['inverse_errors'], 4)
        self.rows[0]['partition'] = 'validation'
        with self.assertRaises(ValueError):
            majority(self.rows)

    def test_control_isolation(self):
        x = torch.randn(2, 4, 8)
        v = torch.ones((2, 4), dtype=torch.bool)
        latest = build_model('latest_only', feature_dim=8)
        expected = latest(x, v).logits
        x[0].fill_(float('nan'))
        v[0].fill_(False)
        torch.testing.assert_close(expected, latest(x,v).logits)
        with self.assertRaises(ValueError):
            build_model('global_pair', feature_dim=8)(x,v)

    def test_weighted_single(self):
        weights = class_weights(list(LABELS)+['stable']*3)
        losses = [weighted_loss(torch.zeros(5), torch.tensor([i]), weights) for i in [0,4]]
        self.assertAlmostEqual(float(losses[0]/losses[1]), 2.)

    def test_resume_in_middle(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i,r in enumerate(self.rows):
                r['path'] = str(Path(tmp)/f'{i}.npz')
                np.savez(r['path'],features=np.random.default_rng(i).normal(size=(2,4,8)),
                         valid=np.ones((2,4),bool))
            def run(n, **kw):
                return train(self.rows, mode='global_pair', model_kwargs={'feature_dim':8},
                             config=TrainConfig(max_steps=n, accumulation=2), **kw)
            run(1,output_dir=tmp)
            resumed = run(3,resume=Path(tmp)/'partial_0001.pt')
            whole = run(3)
            self.assertEqual(resumed['steps'],3)
            for a,b in zip(resumed['model'].parameters(),whole['model'].parameters()):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
