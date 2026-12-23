"""Difference-only models for testing whether longitudinal comparison is learned.

The classifier never receives the individual T0/T1 summaries. The structured
model additionally guarantees the label permutation under exchanging times.
"""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .temporal import _bin_ids

DIFFERENCE_ARMS = ('difference_only', 'difference_equivariant', 'difference_global',
                   'difference_only_32', 'difference_only_16',
                   'difference_drop20', 'difference_drop40', 'difference_drop20_wd100')


class _Bins(nn.Module):
    def __init__(self, feature_dim=768, hidden_dim=64):
        super().__init__()
        self.project = nn.Linear(feature_dim, hidden_dim)
        positions = [torch.where(_bin_ids((12,14,12),(4,4,4)) == i)[0] for i in range(64)]
        padded = nn.utils.rnn.pad_sequence(positions,batch_first=True,padding_value=-1)
        self.register_buffer('present',padded>=0,persistent=False)
        self.register_buffer('positions',padded.clamp_min(0),persistent=False)
        self.width = 64

    def signed_bins(self, features, valid):
        delta, common = self.delta_tokens(features, valid)
        inside = self.present&common[self.positions]
        mean = (delta[self.positions]*inside[...,None]).sum(1)/inside.sum(1).clamp_min(1)[:,None]
        return mean.flatten(), inside.any(1).float()

    def delta_tokens(self, features, valid):
        if features.ndim!=3 or features.shape[0]!=2 or features.shape[1:]!=(2016,768):
            raise ValueError('Expected one ordered feature pair')
        if valid.shape!=(2,2016):
            raise ValueError('Invalid valid mask')
        common = valid[0]&valid[1]
        if not common.any() or not torch.isfinite(features).all():
            raise ValueError('Unusable pair')
        h = F.gelu(self.project(F.normalize(features.float().masked_fill(~common[None,:,None],0),dim=-1,eps=1e-6)))
        return h[1]-h[0], common  # exact sign flip under T0/T1 exchange


class DifferenceOnly(_Bins):
    """Flexible head on signed differences and magnitudes, no absolute summaries."""
    def __init__(self, feature_dim=768, hidden_dim=64, dropout=0.0, **kwargs):
        super().__init__(feature_dim,hidden_dim)
        width = self.width*hidden_dim
        self.head = nn.Linear(2*width+self.width,5)
        self.drop = nn.Dropout(dropout)

    def forward(self, features, valid):
        signed, present = self.signed_bins(features,valid)
        logits = self.head(self.drop(torch.cat([signed,signed.abs(),present])))
        return SimpleNamespace(logits=logits)


class DifferenceEquivariant(_Bins):
    """Exchange T0/T1 => new<->resolved, increased<->decreased, stable fixed.

    Only two signed axes and one even stable score are learnable. No extra
    swapped labels are invented: the symmetry holds by parameterisation.
    """
    def __init__(self, feature_dim=768, hidden_dim=64, **kwargs):
        super().__init__(feature_dim,hidden_dim)
        width = self.width*hidden_dim
        self.direction = nn.Linear(width,2,bias=False)
        self.stable = nn.Linear(width+self.width,1,bias=True)

    def forward(self, features, valid):
        signed, present = self.signed_bins(features,valid)
        d = self.direction(signed)
        stable = self.stable(torch.cat([signed.abs(),present])).squeeze(0)
        logits = torch.stack([d[0],-d[0],d[1],-d[1],stable])
        return SimpleNamespace(logits=logits)


class DifferenceGlobal(_Bins):
    """Smallest temporal baseline: one mean signed hidden difference vector."""
    def __init__(self, feature_dim=768, hidden_dim=64, **kwargs):
        super().__init__(feature_dim,hidden_dim)
        self.head = nn.Linear(2*hidden_dim+1,5,bias=True)

    def forward(self, features, valid):
        delta, common = self.delta_tokens(features, valid)
        signed = delta[common].mean(0)
        logits = self.head(torch.cat([signed,signed.abs(),signed.new_ones(1)]))
        return SimpleNamespace(logits=logits)


def build_difference(mode, **kwargs):
    if mode=='difference_only':
        return DifferenceOnly(**kwargs)
    if mode=='difference_equivariant':
        return DifferenceEquivariant(**kwargs)
    if mode=='difference_global':
        return DifferenceGlobal(**kwargs)
    if mode=='difference_only_32':
        return DifferenceOnly(hidden_dim=32,**kwargs)
    if mode=='difference_only_16':
        return DifferenceOnly(hidden_dim=16,**kwargs)
    if mode=='difference_drop20':
        return DifferenceOnly(dropout=0.2,**kwargs)
    if mode=='difference_drop40':
        return DifferenceOnly(dropout=0.4,**kwargs)
    if mode=='difference_drop20_wd100':
        return DifferenceOnly(dropout=0.2,**kwargs)
    raise ValueError(mode)
