"""Project paired spatial evidence into a language-model embedding prefix."""
from __future__ import annotations

import torch
from torch import nn


class EvidencePrefixProjector(nn.Module):
    """Turn [B,bins,2,H] evidence into two ordered tokens per valid spatial bin.

    The output consists only of continuous embeddings and an attention mask; it
    does not assume a particular Qwen version. ``decoder_dim`` is required and
    must be read from the target decoder configuration before instantiation.
    """

    def __init__(self, evidence_dim: int, decoder_dim: int, num_bins: int = 64):
        super().__init__()
        if min(evidence_dim, decoder_dim, num_bins) <= 0:
            raise ValueError("Dimensions must be positive.")
        self.evidence_dim = evidence_dim
        self.decoder_dim = decoder_dim
        self.num_bins = num_bins
        self.bin_embedding = nn.Parameter(torch.zeros(1, num_bins, 1, evidence_dim))
        self.time_embedding = nn.Parameter(torch.zeros(1, 1, 2, evidence_dim))
        self.norm = nn.LayerNorm(evidence_dim)
        self.project = nn.Linear(evidence_dim, decoder_dim)
        nn.init.normal_(self.bin_embedding, std=0.02)
        nn.init.normal_(self.time_embedding, std=0.02)

    def forward(self, evidence: torch.Tensor, valid_bins: torch.Tensor):
        if evidence.ndim != 4 or evidence.shape[1:] != (self.num_bins, 2, self.evidence_dim):
            raise ValueError(
                f"Expected evidence [B,{self.num_bins},2,{self.evidence_dim}], got {tuple(evidence.shape)}"
            )
        if valid_bins.shape != evidence.shape[:2]:
            raise ValueError("valid_bins must be [B,bins].")
        mask = valid_bins.to(dtype=torch.bool, device=evidence.device)
        clean = evidence.masked_fill(~mask[:, :, None, None], 0)
        inputs = self.norm(clean + self.bin_embedding + self.time_embedding)
        projected = self.project(inputs)  # [B,bins,2,decoder_dim]
        projected = projected.masked_fill(~mask[:, :, None, None], 0)
        attention_mask = mask[:, :, None].expand(-1, -1, 2).reshape(mask.shape[0], 2 * self.num_bins)
        return projected.reshape(mask.shape[0], 2 * self.num_bins, self.decoder_dim), attention_mask
