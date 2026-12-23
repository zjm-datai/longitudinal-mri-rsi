"""Numeric preprocessing audited against BrainDiff snapshot e9f15f1.

No model or clinical labels are read here. The functions operate on one brain
volume at a time and return the raw 4x16x16 patches expected by NeuroVFM.
"""
from __future__ import annotations

import numpy as np

TARGET_SHAPE = (193, 229, 193)
GRID_SHAPE = (48, 224, 192)
PATCH = (4, 16, 16)
GRID = (12, 14, 12)
N_TOKENS = int(np.prod(GRID))
TOKEN_DIM = int(np.prod(PATCH))


def fixed_scale(volume: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(volume, dtype=np.float32)
    if mask is None:
        foreground = values[values > 0]
    else:
        foreground = values[np.asarray(mask, dtype=bool)]
    if foreground.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    low, high = np.percentile(foreground, [0.5, 99.5])
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def to_neurovfm_grid(volume: np.ndarray, axcodes: tuple[str, str, str]) -> np.ndarray:
    """Exact coordinate transform from BrainDiff e9f15f1 transforms.py."""
    if tuple(axcodes) != ("R", "A", "S"):
        raise ValueError(f"Expected RAS template volumes, got {axcodes}")
    values = np.asarray(volume)
    if values.shape != TARGET_SHAPE:
        raise ValueError(f"Expected {TARGET_SHAPE}, got {values.shape}")
    # RAS -> RPI flips both A and S, then the axes are put into D,H,W order.
    values = np.flip(values, axis=1)
    values = np.flip(values, axis=2)
    values = np.transpose(values, (2, 1, 0)).copy()
    # Area-average groups of four 1 mm slices to the 4 mm model grid.
    values = values[:192].reshape(48, 4, 229, 193).mean(axis=1)
    values = values[:, 2:226, 0:192]
    expected = GRID_SHAPE
    if values.shape != expected:
        raise RuntimeError(f"Grid transform produced {values.shape}, expected {expected}")
    return values.astype(np.float32)


def tokenize_grid(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert [48,224,192] grid to [2016,1024] half patches and a coverage mask."""
    values = np.asarray(grid)
    if values.shape != GRID_SHAPE:
        raise ValueError(f"Expected {GRID_SHAPE}, got {values.shape}")
    tokens = (
        values.reshape(12, 4, 14, 16, 12, 16)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(N_TOKENS, TOKEN_DIM)
    )
    valid = (tokens > 0).any(axis=-1)
    return tokens.astype(np.float16), valid.astype(bool)


def prepare_volume(volume: np.ndarray, axcodes: tuple[str, str, str]) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(volume).all():
        raise ValueError('Non-finite MRI')
    grid = to_neurovfm_grid(volume, axcodes)
    return tokenize_grid(fixed_scale(grid))


def prepare_pair(
    t0: np.ndarray,
    t1: np.ndarray,
    axcodes_t0: tuple[str, str, str] = ("R", "A", "S"),
    axcodes_t1: tuple[str, str, str] = ("R", "A", "S"),
) -> dict[str, np.ndarray]:
    a, a_valid = prepare_volume(t0, axcodes_t0)
    b, b_valid = prepare_volume(t1, axcodes_t1)
    return {
        "tokens": np.stack((a, b), axis=0),
        "valid": np.stack((a_valid, b_valid), axis=0),
    }
