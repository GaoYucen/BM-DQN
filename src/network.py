import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class NoisyLinear(nn.Linear):
    def __init__(self, dim, sigma):
        super().__init__(dim, 1, bias=False)
        self.sigma = nn.Parameter(torch.full_like(self.weight, sigma))
        self.register_buffer("noise", torch.zeros_like(self.weight), persistent=False)

    def effective(self):
        return self.weight + self.sigma * self.noise if self.training else self.weight

    def forward(self, x):
        return F.linear(x, self.effective()).squeeze(-1)


class BMDQN(nn.Module):
    def __init__(self, unmasked=False):
        super().__init__()
        self.unmasked = unmasked
        self.value = nn.Sequential(
            nn.Linear(43, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            NoisyLinear(32, 0.01),
        )
        self.local = nn.Linear(20, 16)
        self.adv = NoisyLinear(36, 0.055)

    def reset_noise(self):
        for layer in (self.adv, self.value[-1]):
            layer.noise.normal_()

    def forward(self, x, g):
        valid = x[..., 0] > 0
        if self.unmasked:
            # Only exclude tensor padding beyond this cluster's 2*n action space.
            valid = torch.arange(x.shape[1])[None, :] < (g[:, 42:43] * 20).round()
        a = self.adv(torch.cat([F.relu(self.local(x)), x], -1))
        mean = (a * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp(
            min=1
        )
        return (self.value(g)[:, None] + a - mean).masked_fill(~valid, -torch.inf)

    @torch.no_grad()
    def export(self):
        return (
            torch.cat(
                [
                    self.local.weight.T.flatten(),
                    self.local.bias,
                    self.adv.effective().flatten(),
                ]
            )
            .double()
            .numpy()
        )


def reward(x, actions, kind):
    # Normalized absolute utilization gap reduction on the affected server (before deletions).
    if kind == "no_br":
        return np.ones(len(x), dtype=np.float32)
    i = np.arange(len(x))
    gap = x[:, :, 17] * (x[:, :, 4] + x[:, :, 5]) * 0.5
    # Local balance and the cost of destroying capacity for a paired request.
    # Centering by the feasible-action mean removes request-wide effects.
    score = (
        0.20 * x[:, :, 17]
        - 0.38 * x[:, :, 10]
        - 0.52 * x[:, :, 11]
        - 0.11 * x[:, :, 12]
        - 0.92 * x[:, :, 13]
        - 0.23 * x[:, :, 14]
        + 0.25 * x[:, :, 15]
        - 0.33 * x[:, :, 8]
        + 0.055 * x[:, :, 16]
    )
    valid = x[:, :, 0] > 0
    centered = score[i, actions] - (score * valid).sum(1) / valid.sum(1)
    return 1 + 0.5 * gap[i, actions] + 0.5 * centered
