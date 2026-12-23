"""CPU/GPU trainer for frozen BrainDiff feature pairs.

This trains only the lightweight longitudinal compressor. It never runs an MRI
encoder or the language decoder.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .temporal import LongitudinalCompressor

LABELS = ("new", "resolved", "increased", "decreased", "stable")
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}


@dataclass
class TrainConfig:
    epochs: int = 10
    accumulation: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    seed: int = 17
    max_steps: int = 0


def class_weights(labels):
    counts = np.array([sum(label == name for label in labels) for name in LABELS], dtype=np.float64)
    if (counts == 0).any():
        raise ValueError("All five labels must exist in the training stream.")
    weights = counts ** -0.5
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def weighted_loss(logits, target, weights):
    # Mean reduction divides by the sole target's weight when batch size is 1.
    return F.cross_entropy(logits[None], target, weight=weights, reduction='sum')


def build_model(mode, **kwargs):
    if mode in ('latest_only', 'global_pair'):
        from .controls import GlobalControl
        return GlobalControl(mode, **kwargs)
    return LongitudinalCompressor(mode=mode, **kwargs)


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_feature_pair(path):
    with np.load(path) as archive:
        names = set(archive.files)
        if {'features_bits', 'valid'} <= names:
            bits = archive['features_bits']
            if bits.dtype != np.uint16:
                raise ValueError('BF16 storage must be uint16 bits.')
            # BF16 values are stored losslessly as raw bits, not as FP16 numbers.
            signed = np.ascontiguousarray(bits).view(np.int16)
            features = torch.from_numpy(signed).view(torch.bfloat16).float()
        elif set(archive.files) == {'features', 'valid'}:
            features = torch.from_numpy(archive['features'].astype(np.float32))
        else:
            raise ValueError('Unknown feature shard schema.')
        valid = torch.from_numpy(archive['valid'].astype(bool))
    if features.ndim != 3 or features.shape[0] != 2 or valid.shape != features.shape[:2]:
        raise ValueError("Invalid feature pair shape.")
    if not torch.isfinite(features[valid]).all():
        raise ValueError("Non-finite valid feature value.")
    return features, valid


def train(
    rows,
    *,
    mode="independent",
    config=TrainConfig(),
    model_kwargs=None,
    output_dir=None,
    device="cpu",
    resume=None,
):
    """Train from feature rows ``{path,label,case_id,patient_uid,partition}``.

    Rows must describe a frozen patient-disjoint split. One step uses up to four
    samples and the final partial group is normalized by its actual size.
    """
    if not rows:
        raise ValueError("No training rows.")
    if len({row["patient_uid"] for row in rows}) != len(rows):
        raise ValueError("Training rows must be patient-disjoint.")
    if any(row["partition"] != "train" for row in rows):
        raise ValueError("Only training rows are accepted by this entry point.")
    if any(row["label"] not in LABEL_TO_INDEX for row in rows):
        raise ValueError("Unknown label.")
    _seed_everything(config.seed)
    device = torch.device(device)
    kwargs = dict(model_kwargs or {})
    model = build_model(mode, **kwargs).to(device)
    weights = class_weights([row["label"] for row in rows]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    start_epoch = 0
    history = []
    step_count = start_offset = 0
    identity = hashlib.sha256(json.dumps([(r['case_id'], r['patient_uid'], r['label'],
        manifest_digest(r['path'])) for r in rows]).encode()).hexdigest()
    if resume is not None:
        state = torch.load(resume, map_location=device, weights_only=True)
        if state.get('identity') != identity or any(state['config'][k] != getattr(config,k)
                for k in ('seed','learning_rate','accumulation','weight_decay')):
            raise ValueError('Resume cohort or optimization differs.')
        if state["mode"] != mode or state["model_kwargs"] != kwargs:
            raise ValueError("Resume checkpoint architecture differs.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, start_offset, step_count = state['cursor']
        history = state['history']
        if config.max_steps and step_count >= config.max_steps:
            raise ValueError('Step budget already exhausted')
    output_dir = Path(output_dir) if output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    for epoch in range(start_epoch, config.epochs):
        order = list(rows)
        random.Random(config.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for offset in range(start_offset, len(order), config.accumulation):
            group = order[offset: offset + config.accumulation]
            group_loss = 0.0
            for row in group:
                features, valid = _load_feature_pair(row["path"])
                features = features.to(device)
                valid = valid.to(device)
                output = model(features, valid)
                target = torch.tensor([LABEL_TO_INDEX[row["label"]]], dtype=torch.long, device=device)
                loss = weighted_loss(output.logits, target, weights)
                (loss / len(group)).backward()
                group_loss += float(loss.detach()) / len(group)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(group_loss)
            step_count += 1
            if config.max_steps and step_count >= config.max_steps:
                break
        start_offset = 0
        end = offset + len(group)
        partial = end < len(order)
        history.append({"epoch": epoch + 1, "partial": partial, "steps": len(losses), "loss": float(np.mean(losses))})
        if output_dir:
            checkpoint = {
                'identity': identity,
                'cursor': (epoch, end, step_count) if partial else (epoch + 1, 0, step_count),
                "epoch": epoch + 1,
                "mode": mode,
                "model_kwargs": kwargs,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "labels": LABELS,
                "config": config.__dict__,
                "history": history,
            }
            path = output_dir / (f'partial_{step_count:04d}.pt' if partial else f"epoch_{epoch + 1:02d}.pt")
            if path.exists():
                raise FileExistsError(path)
            torch.save(checkpoint, path)
        if config.max_steps and step_count >= config.max_steps:
            break
    return {"model": model, "history": history, "steps": step_count}


def manifest_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
