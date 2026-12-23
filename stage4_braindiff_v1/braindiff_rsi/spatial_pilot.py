"""Single-pair training on prechecked features, with vectorized within-bin attention."""
import hashlib
import random
from collections import Counter

import torch
from torch.nn import functional as F

from .metrics import score
from .temporal import MODES, LongitudinalCompressor, LongitudinalOutput
from .train import LABELS, LABEL_TO_INDEX, build_model, class_weights, weighted_loss

SEEDS = (17, 29, 41)
ARMS = ('latest_only', 'global_pair', *MODES)
SHUFFLES = 5


class PackedCompressor(LongitudinalCompressor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        bins = [torch.where(self.bin_ids == i)[0] for i in range(self.num_bins)]
        positions = torch.nn.utils.rnn.pad_sequence(bins, batch_first=True, padding_value=-1)
        self.register_buffer('present', positions >= 0, persistent=False)
        self.register_buffer('positions', positions.clamp_min(0), persistent=False)

    def forward(self, features, valid):
        # Exactly one pair. Preflight checks shapes and finite values before training.
        common = valid[0] & valid[1]
        if not common.any():
            raise ValueError('No common field of view')
        h = self._embedded(features.float().masked_fill(~common[None, :, None], 0))
        scores = self.token_score(h).squeeze(-1)
        if self.mode != 'independent':
            scores = scores.mean(0, keepdim=True)
            if self.mode == 'shared_difference':
                unit = F.normalize(h, dim=-1, eps=1e-6)
                scores = scores + (1 - (unit[0] * unit[1]).sum(-1))
        inside = self.present & common[self.positions]
        weights = scores[:, self.positions].masked_fill(~inside, -1e9).softmax(-1) * inside
        z = (weights[..., None] * h[:, self.positions]).sum(2).transpose(0, 1)
        a, b = z.unbind(1)
        delta = b - a
        regions = self.bin_mlp(torch.cat([a, b, delta, delta.abs()], -1))
        mask = inside.any(-1)
        attention = self.bin_score(regions).squeeze(-1).masked_fill(~mask, -1e9).softmax(0)
        logits = self.classifier((regions * attention[:, None]).sum(0))
        return LongitudinalOutput(logits, delta, z, mask)


def shuffled(x, mask, key, repeat):
    # Permute only T1 at jointly valid coordinates, preserving both masks and all values.
    seed = int(hashlib.sha256(f'spatial-v1:{key}:{repeat}'.encode()).hexdigest()[:15], 16)
    idx = (mask[0] & mask[1]).nonzero().flatten()
    if len(idx) < 2:
        raise ValueError('No usable spatial correspondence')
    order = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed))
    idx = idx[order.to(idx.device)]
    result = x.clone()
    result[1, idx] = x[1, idx.roll(1)]
    return result


def fit(rows, cache, arm, cfg, check, *, after_epoch=None, balanced=False, uniform_loss=False):
    from .temporal_contrast import DIFFERENCE_ARMS, build_difference
    if (arm not in ARMS + DIFFERENCE_ARMS or any(r['partition'] != 'train' for r in rows)
            or len({r['patient_uid'] for r in rows}) != len(rows)):
        raise ValueError('Training cohort or arm invalid')
    device = cache[rows[0]['case_id']][0].device
    torch.manual_seed(cfg.seed)
    model = (PackedCompressor(mode=arm) if arm in MODES else build_difference(arm) if arm in DIFFERENCE_ARMS
             else build_model(arm)).to(device)
    weights = class_weights([r['change'] for r in rows]).to(device)
    if uniform_loss:
        weights.fill_(1.)
    if balanced:
        from .balance import balanced_epochs
        schedule = balanced_epochs(rows, cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    targets = torch.arange(len(LABELS), device=device)
    history = []
    steps = 0
    for epoch in range(cfg.epochs):
        if balanced:
            order = next(schedule)
        else:
            order = list(rows)
            random.Random(cfg.seed + epoch).shuffle(order)
        losses = []
        for offset in range(0, len(order), cfg.accumulation):
            check()
            group = order[offset:offset + cfg.accumulation]
            opt.zero_grad(set_to_none=True)
            for row in group:
                logits = model(*cache[row['case_id']]).logits
                i = LABEL_TO_INDEX[row['change']]
                loss = weighted_loss(logits, targets[i:i+1], weights)
                (loss / len(group)).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            steps += 1
        history.append(float(torch.stack(losses).mean()))
        if after_epoch is not None:
            model.eval()
            with torch.no_grad():
                stop = after_epoch(epoch+1, steps, model)
            model.train()
            if stop:
                break
    return model.eval(), steps, history


@torch.no_grad()
def evaluate(model, rows, cache, probes=False):
    if any(r['partition'] != ('validation' if probes else 'train') for r in rows):
        raise ValueError('Evaluation partition mismatch')
    detail = {}
    for row in rows:
        key = row['case_id']
        x, mask = cache[key]
        def predict(features, valid):
            z = model(features, valid).logits
            if not torch.isfinite(z).all():
                raise ValueError('Non-finite score')
            return dict(label=LABELS[int(z.argmax())], probs=z.softmax(-1).tolist())
        detail[key] = dict(normal=predict(x, mask))
        if probes:
            detail[key]['swap'] = predict(x.flip(0), mask.flip(0))
            for i in range(SHUFFLES):
                detail[key][f'perm{i}'] = predict(shuffled(x, mask, key, i), mask)
    def labels(cond):
        return {key:v[cond]['label'] for key,v in detail.items()}
    pred = labels('normal')
    stats = score(rows, pred, labels('swap') if probes else None)
    stats.pop('errors')
    stats['predictions'] = dict(Counter(pred.values()))
    stats['correct'] = sum(pred[r['case_id']] == r['change'] for r in rows)
    stats['changed_correct'] = sum(pred[r['case_id']] == r['change'] != 'stable' for r in rows)
    if probes:
        stats['swap_changed'] = sum(v['swap']['label'] != v['normal']['label'] for v in detail.values())
        stats['perm_f1'] = [score(rows, labels(f'perm{i}'))['macro_f1'] for i in range(SHUFFLES)]
        stats['perm_changed'] = sum(v[f'perm{i}']['label'] != v['normal']['label']
                                    for v in detail.values() for i in range(SHUFFLES))
        stats['perm_mean_prob_shift'] = sum(max(abs(a-b) for a,b in zip(v['normal']['probs'],v[f'perm{i}']['probs']))
            for v in detail.values() for i in range(SHUFFLES)) / (len(rows)*SHUFFLES)
    return stats, detail
