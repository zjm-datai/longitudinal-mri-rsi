"""Spatial longitudinal compression for pre-extracted BrainDiff features.

The input contract is one modality with two ordered timepoints:
    features: [batch, 2, tokens, feature_dim]
    valid:    [batch, 2, tokens] (optional boolean mask)

The input is expected to come from a fixed 12 x 14 x 12 NeuroVFM token grid.
All three compression modes have the same trainable parameter count.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("independent", "shared", "shared_difference")


def _balanced_bins(size: int, bins: int) -> tuple[int, ...]:
    """Return near-equal bin lengths, putting remainder bins toward the center."""
    if size < bins or bins < 1:
        raise ValueError("Each axis needs at least one token per spatial bin.")
    base, remainder = divmod(size, bins)
    result = [base] * bins
    center_first = sorted(
        range(bins), key=lambda index: (abs((index + 0.5) - bins / 2), index)
    )
    for index in center_first[:remainder]:
        result[index] += 1
    return tuple(result)


def _bin_ids(grid_shape: tuple[int, int, int], spatial_bins: tuple[int, int, int]) -> torch.Tensor:
    axes = []
    for size, bins in zip(grid_shape, spatial_bins):
        ids = []
        for bin_index, length in enumerate(_balanced_bins(size, bins)):
            ids.extend([bin_index] * length)
        axes.append(torch.tensor(ids, dtype=torch.long))
    d, h, w = torch.meshgrid(*axes, indexing="ij")
    return ((d * spatial_bins[1] + h) * spatial_bins[2] + w).reshape(-1)


@dataclass
class LongitudinalOutput:
    logits: torch.Tensor
    difference_embedding: torch.Tensor
    time_embeddings: torch.Tensor
    valid_bins: torch.Tensor


class LongitudinalCompressor(nn.Module):
    """Compare ordered T0/T1 spatial feature grids before compressing them.

    independent: each timepoint learns its own within-bin token weights.
    shared: both timepoints share one weight vector per spatial bin.
    shared_difference: shared weights with an additional symmetric dissimilarity
        cue. The cue changes which regions are retained; it does not hard-code
        the output label under time reversal.
    """

    def __init__(
        self,
        *,
        feature_dim: int = 768,
        hidden_dim: int = 64,
        grid_shape: tuple[int, int, int] = (12, 14, 12),
        spatial_bins: tuple[int, int, int] = (4, 4, 4),
        num_classes: int = 5,
        mode: str = "independent",
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown compression mode: {mode}")
        if len(grid_shape) != 3 or len(spatial_bins) != 3:
            raise ValueError("grid_shape and spatial_bins must be three-dimensional.")
        if any(size < bins for size, bins in zip(grid_shape, spatial_bins)):
            raise ValueError("A spatial bin cannot be empty.")
        self.mode = mode
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.grid_shape = tuple(grid_shape)
        self.spatial_bins = tuple(spatial_bins)
        self.num_tokens = int(torch.tensor(grid_shape).prod())
        self.num_bins = int(torch.tensor(spatial_bins).prod())
        self.register_buffer("bin_ids", _bin_ids(self.grid_shape, self.spatial_bins), persistent=False)
        self.project = nn.Linear(feature_dim, hidden_dim)
        self.token_score = nn.Linear(hidden_dim, 1)
        self.bin_mlp = nn.Sequential(nn.Linear(4 * hidden_dim, hidden_dim), nn.GELU())
        self.bin_score = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _embedded(self, features: torch.Tensor) -> torch.Tensor:
        # Normalize before the trainable projection so this tensor's scale is stable.
        return F.gelu(self.project(F.normalize(features, dim=-1, eps=1e-6)))

    def forward(
        self,
        features: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> LongitudinalOutput:
        single = features.ndim == 3
        if single:
            features = features.unsqueeze(0)
        if features.ndim != 4 or features.shape[1] != 2 or features.shape[2] != self.num_tokens:
            raise ValueError(
                f"Expected features [B,2,{self.num_tokens},D], got {tuple(features.shape)}"
            )
        batch, _, tokens, dim = features.shape
        if dim != self.feature_dim:
            raise ValueError(f"Expected feature dimension {self.feature_dim}, got {dim}")
        if valid is None:
            valid = torch.ones((batch, 2, tokens), dtype=torch.bool, device=features.device)
        if single and valid.ndim == 2:
            valid = valid.unsqueeze(0)
        if valid.shape != (batch, 2, tokens):
            raise ValueError(f"valid must have shape {(batch, 2, tokens)}, got {tuple(valid.shape)}")
        valid = valid.to(device=features.device, dtype=torch.bool)
        common = valid[:, 0] & valid[:, 1]
        if not bool(common.any(dim=1).all()):
            raise ValueError("No token is jointly valid at T0 and T1.")

        features = features.masked_fill(~common[:, None, :, None], 0).to(self.project.weight.dtype)
        if not torch.isfinite(features).all():
            raise ValueError('Non-finite features')
        h = self._embedded(features)
        token_score = self.token_score(h).squeeze(-1)  # [B,2,N]
        embeddings = []
        valid_bins = []
        bin_ids = self.bin_ids.to(features.device)

        for bin_index in range(self.num_bins):
            inside = common & (bin_ids == bin_index).unsqueeze(0)
            has_region = inside.any(dim=-1)
            valid_bins.append(has_region)
            masked_t0 = token_score[:, 0].masked_fill(~inside, -1e9)
            masked_t1 = token_score[:, 1].masked_fill(~inside, -1e9)
            if self.mode == "independent":
                w0 = torch.softmax(masked_t0, dim=-1)
                w1 = torch.softmax(masked_t1, dim=-1)
            else:
                combined = 0.5 * (token_score[:, 0] + token_score[:, 1])
                if self.mode == "shared_difference":
                    similarity = (F.normalize(h[:, 0], dim=-1, eps=1e-6) *
                                  F.normalize(h[:, 1], dim=-1, eps=1e-6)).sum(dim=-1)
                    combined = combined + (1.0 - similarity)
                combined = combined.masked_fill(~inside, -1e9)
                shared_weight = torch.softmax(combined, dim=-1)
                w0 = w1 = shared_weight
            z0 = torch.sum((w0 * inside).unsqueeze(-1) * h[:, 0], dim=1)
            z1 = torch.sum((w1 * inside).unsqueeze(-1) * h[:, 1], dim=1)
            embeddings.append(torch.stack((z0, z1), dim=1))

        z = torch.stack(embeddings, dim=1)  # [B,bins,2,H]
        valid_bins_tensor = torch.stack(valid_bins, dim=-1)  # [B,bins]
        z0, z1 = z[:, :, 0], z[:, :, 1]
        delta = z1 - z0
        combined = torch.cat((z0, z1, delta, delta.abs()), dim=-1).to(dtype=z.dtype)
        # Match the hidden dtype used by the frozen encoder/solver.
        combined = combined.to(dtype=self.project.weight.dtype)
        region = self.bin_mlp(combined)
        region_score = self.bin_score(region).squeeze(-1)
        region_score = region_score.masked_fill(~valid_bins_tensor, -1e9)
        region_weight = torch.softmax(region_score, dim=-1)
        pooled = torch.sum(region_weight.unsqueeze(-1) * region, dim=1)
        logits = self.classifier(pooled)
        if single:
            logits = logits.squeeze(0)
            z = z.squeeze(0)
            valid_bins_tensor = valid_bins_tensor.squeeze(0)
        return LongitudinalOutput(
            logits=logits,
            difference_embedding=delta.squeeze(0) if single else delta,
            time_embeddings=z,
            valid_bins=valid_bins_tensor,
        )
