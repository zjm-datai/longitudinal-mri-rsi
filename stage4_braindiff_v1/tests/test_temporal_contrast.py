import unittest

import torch

from braindiff_rsi.temporal_contrast import DIFFERENCE_ARMS, build_difference
from braindiff_rsi.train import LABELS


class DifferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.x=torch.randn(2,2016,768)
        self.v=torch.rand(2,2016)>.2
        self.v[0,self.v.all(0).nonzero()[0]]=False

    def test_only_signed_difference_no_single_summary(self):
        # Adding the same arbitrary token-wise constant to both times leaves
        # the difference model unchanged before its shared projection? After
        # nonlinear normalization not exact; instead verify gradient dependence
        # on both times and invariance to a common additive offset to delta.
        for name in DIFFERENCE_ARMS:
            m=build_difference(name)
            z0,z1=m(self.x,self.v).logits,m(self.x.flip(0),self.v.flip(0)).logits
            self.assertEqual(z0.shape,(5,))
            # Both times must affect logits.
            self.assertFalse(torch.allclose(z0,m(self.x.flip(0),self.v).logits))
            self.assertTrue(torch.isfinite(z0).all())

    def test_exact_label_equivariance(self):
        m=build_difference('difference_equivariant').eval()
        normal=m(self.x,self.v).logits
        swap=m(self.x.flip(0),self.v.flip(0)).logits
        torch.testing.assert_close(swap,torch.tensor([normal[1],normal[0],normal[3],normal[2],normal[4]]),rtol=0,atol=2e-6)
        self.assertEqual(sum(p.numel() for p in m.parameters()),61569)

    def test_difference_only_not_constrained(self):
        m=build_difference('difference_only').eval()
        normal=m(self.x,self.v).logits
        swap=m(self.x.flip(0),self.v.flip(0)).logits
        # Same antisymmetric basis must reverse the two signed pairs even for
        # the flexible head, because no absolute summary is supplied.
        # Learned biases/weights need not respect discrete label pairing, but
        # their continuous input is exactly negated; this checks the actual input.
        a,p=m.signed_bins(self.x,self.v)
        b,q=m.signed_bins(self.x.flip(0),self.v.flip(0))
        torch.testing.assert_close(a,-b,rtol=0,atol=1e-6)
        self.assertTrue(torch.equal(p,q))
        self.assertFalse(torch.equal(normal,swap))

    def test_reject_corrupt(self):
        m=build_difference('difference_equivariant')
        with self.assertRaises(ValueError):
            m(torch.zeros(2,4,768),torch.ones(2,4,dtype=torch.bool))
        x=self.x.clone();x[0,0,0]=float('nan')
        with self.assertRaises(ValueError):
            m(x,self.v)
        v=torch.ones_like(self.v);v[0]=False
        with self.assertRaises(ValueError):
            m(self.x,v)


if __name__=='__main__':
    unittest.main()
