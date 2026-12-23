"""Non-spatial controls. Latest-only must never access T0 even via its mask."""
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


class GlobalControl(nn.Module):
    def __init__(self, mode, feature_dim=768, hidden_dim=64, num_classes=5):
        super().__init__()
        if mode not in ('latest_only', 'global_pair'):
            raise ValueError(mode)
        self.latest = mode == 'latest_only'
        self.proj = nn.Linear(feature_dim, hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim * (1 if self.latest else 4), hidden_dim),
                                  nn.GELU(), nn.Linear(hidden_dim, num_classes))

    def forward(self, features, valid):
        if features.ndim != 3 or features.shape[0] != 2 or valid.shape != features.shape[:2]:
            raise ValueError('Expected a single ordered pair')
        if self.latest:
            features, valid = features[1:], valid[1:]
        else:
            valid = (valid[0] & valid[1]).expand_as(valid)
        if not valid.any(-1).all() or not torch.isfinite(features[valid]).all():
            raise ValueError('No usable features')
        h = F.gelu(self.proj(F.normalize(features.masked_fill(~valid[..., None], 0).float(), dim=-1)))
        z = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        if self.latest:
            pooled = z[0]
        else:
            delta = z[1] - z[0]
            pooled = torch.cat([z[0], z[1], delta, delta.abs()])
        return SimpleNamespace(logits=self.head(pooled))
