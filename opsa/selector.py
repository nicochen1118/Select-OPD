"""Selector and Stage I variance-preserving surrogate (paper Sections 3.3–3.5)."""

import torch
from torch import nn


def standardize(scores):
    return (scores - scores.mean()) / (scores.std(unbiased=False) + 1e-6)


def token_budget(ratio, count):
    return max(1, round(ratio * count))


def fixed_gates(scores, count, temperature):
    if count == scores.numel():
        return torch.ones_like(scores) + 0 * scores

    normalized = standardize(scores)
    with torch.no_grad():
        lo = normalized.min() - 32 * temperature
        hi = normalized.max() + 32 * temperature
        for _ in range(32):
            mid = (lo + hi) / 2
            keeps_too_many = ((normalized - mid) / temperature).sigmoid().sum() > count
            lo = torch.where(keeps_too_many, mid, lo)
            hi = torch.where(keeps_too_many, hi, mid)
        threshold = (lo + hi) / 2
    return ((normalized - threshold) / temperature).sigmoid()


class Selector(nn.Module):
    def __init__(self, hidden_size, variant, ratio, bounds=None):
        super().__init__()
        if variant not in {"vis", "fusion", "adaptive"} or not 0 < ratio <= 1:
            raise ValueError("Invalid selector or keep ratio")
        if bounds is None:
            bounds = {0.25: (0.10, 0.50), 0.15: (0.05, 0.30), 0.05: (0.01, 0.15)}.get(ratio)
        if variant == "adaptive" and (
            bounds is None or not 0 < bounds[0] <= ratio <= bounds[1] <= 1
        ):
            raise ValueError("Adaptive bounds must contain the target ratio")
        self.settings = dict(hidden_size=hidden_size, variant=variant, ratio=ratio, bounds=bounds)
        self.variant, self.ratio, self.bounds = variant, ratio, bounds
        width = 256
        self.visual = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width))
        layer = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=1024, dropout=0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        if variant != "adaptive":
            self.visual_score = nn.Linear(width, 1, bias=False)
        if variant != "vis":
            self.query = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width))
            self.query_score = nn.Linear(width, 1, bias=False)
        if variant == "fusion":
            self.mix = nn.Parameter(torch.zeros(()))
        if variant == "adaptive":
            self.threshold = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, visual, query, temperature, soft=False):
        z = self.context(self.visual(visual.float()).unsqueeze(0)).squeeze(0)
        count = token_budget(self.ratio, z.shape[0])
        gates = None
        if self.variant == "vis":
            scores = self.visual_score(z).squeeze(-1)
        else:
            u = self.query(query.float())
            scores = self.query_score(z * u).squeeze(-1)
            if self.variant == "fusion":
                weight = self.mix.sigmoid()
                visual_scores = self.visual_score(z).squeeze(-1)
                scores = weight * standardize(visual_scores) + (1 - weight) * standardize(scores)
            else:
                threshold = self.threshold(torch.cat((z.mean(0), u))).squeeze()
                gates = ((standardize(scores) - threshold) / temperature).sigmoid()
                hard = (gates.detach() >= 0.5).nonzero().flatten()
                lower, upper = (token_budget(r, len(z)) for r in self.bounds)
                if lower <= hard.numel() <= upper:
                    return hard, gates if soft else None
                count = min(upper, max(lower, hard.numel()))

        # Stable sorting also fixes tie behavior at the selection boundary.
        keep = scores.detach().argsort(descending=True, stable=True)[:count].sort().values
        if soft and gates is None:
            gates = fixed_gates(scores, count, temperature)
        return keep, gates if soft else None


class Denoiser(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Linear(hidden_size, 256), nn.GELU(), nn.Linear(256, hidden_size),
        )

    def forward(self, features, gates):
        alpha = gates.clamp(1e-4, 1 - 1e-4).unsqueeze(-1)
        noisy = alpha.sqrt() * features.float() + (1 - alpha).sqrt() * torch.randn_like(
            features, dtype=torch.float32
        )
        return (noisy + 0.1 * self.residual(noisy).tanh()).to(features.dtype)
