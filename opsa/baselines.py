"""Conditional DPP pruning on post-projector Qwen visual features."""

import torch
from torch.nn import functional as F

from .selector import token_budget


class CDPruner:
    def __init__(self, ratio, minimum=1):
        self.ratio = ratio
        self.minimum = minimum

    @torch.no_grad()
    def __call__(self, visual, query, temperature=None, soft=False):
        count = min(len(visual), max(self.minimum, token_budget(self.ratio, len(visual))))
        if count == len(visual):
            return torch.arange(count, device=visual.device), None
        features = F.normalize(visual.float(), dim=-1)
        relevance = features @ F.normalize(query.float(), dim=0)
        extent = relevance.max() - relevance.min()
        quality = torch.where(extent > 1e-6, (relevance - relevance.min()) / extent.clamp_min(1e-6), 1)
        features = features * quality.clamp_min(1e-6)[:, None]
        diagonal = features.square().sum(-1) + 1e-6
        factors = features.new_zeros(count, len(visual))
        kept = torch.empty(count, device=features.device, dtype=torch.long)
        indices = torch.arange(len(visual), device=features.device)
        for i in range(count):
            best = diagonal.argmax().reshape(1)
            kept[i:i + 1] = best
            row = (features @ features.index_select(0, best).T).squeeze(-1)
            row += (indices == best) * 1e-6
            column = factors[:i].index_select(1, best)
            correction = (factors[:i].T @ column).squeeze(-1)
            factor = (row - correction) / diagonal.index_select(0, best).clamp_min(1e-8).sqrt()
            factors[i] = factor
            diagonal = (diagonal - factor.square()).clamp_min(0)
            diagonal.scatter_(0, kept[:i + 1], -torch.inf)
        return kept.sort().values, None
