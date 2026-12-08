"""Anisotropic strip residual block (ASBlock).

Motivation: strip-steel defects (scratches, rolled-in scale, crazing networks) are
elongated; a square 3x3 depthwise kernel spends the same budget in both directions.
ASBlock runs two orthogonal depthwise strip kernels (1xk and kx1) in parallel and
mixes them with per-channel learnable weights, so the effective receptive field can
become elongated along either axis depending on the input channel.

The mixing weights are initialized to a large negative bias, so at step 0 the block
is numerically close to the identity and pretrained weights transfer unharmed.
"""

import torch
from torch import nn

from ..block import C3k2
from ..conv import Conv

__all__ = ("ASBlock", "C3k2AS")


class ASBlock(nn.Module):
    """Identity-initialised anisotropic (1xk / kx1) depthwise residual."""

    def __init__(self, c: int, k: int = 7):
        super().__init__()
        self.dw_h = Conv(c, c, (1, k), 1, g=c, act=False)  # horizontal strip
        self.dw_v = Conv(c, c, (k, 1), 1, g=c, act=False)  # vertical strip
        self.gate = nn.Parameter(torch.full((2, c), -8.0))
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.gate.sigmoid()
        y = self.dw_h(x) * w[0].view(1, -1, 1, 1) + self.dw_v(x) * w[1].view(1, -1, 1, 1)
        return x + self.act(y)


class C3k2AS(C3k2):
    """C3k2 followed by an anisotropic residual. Drop-in: same signature as C3k2."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
        k: int = 7,
    ):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        self.asb = ASBlock(c2, k)

    def forward(self, x, *args):
        return self.asb(super().forward(x, *args))
