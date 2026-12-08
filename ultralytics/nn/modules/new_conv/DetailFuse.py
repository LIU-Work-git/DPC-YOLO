"""Detail re-injection for a pruned detection level (DetailFuse).

Dropping the stride-8 detection level saves the most expensive head branches, but the
stride-8 features still carry the fine texture that the harder classes (crazing,
inclusion borders) rely on.  DetailFuse keeps those features as *context* instead of
as a detector: the stride-8 map is projected to half resolution with a depthwise
stride-2 conv plus a 1x1 conv, and added into the fused stride-16 feature.

The residual gate is zero-initialised, so at step 0 the block is an exact identity of
the main branch.
"""

from __future__ import annotations

import torch
from torch import nn

from ..block import C3k2
from ..conv import Conv

__all__ = ("C3k2DF", "DetailFuse")


class DetailFuse(nn.Module):
    """Add a down-projected high-resolution side branch into a lower-resolution main branch."""

    def __init__(self, c_main: int, c_side: int, c_out: int | None = None):
        super().__init__()
        c_out = c_out or c_main
        self.side = nn.Sequential(Conv(c_side, c_side, 3, 2, g=c_side), Conv(c_side, c_out, 1))
        self.proj = Conv(c_main, c_out, 1) if c_main != c_out else nn.Identity()
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        main, side = x[0], x[1]
        return self.proj(main) + self.gate.tanh() * self.side(side)


class C3k2DF(C3k2):
    """C3k2 whose input is (main, side); keeps C3k2's parameter names for weight transfer.

    The side branch is injected *after* cv1's channel compression, so it only has to project to the internal width (c2 *
    e) instead of the full fused width.
    """

    def __init__(
        self,
        c1_main: int,
        c1_side: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1_main, c2, n, c3k, e, g, shortcut)
        inner = self.c  # width of one chunk after cv1
        self.side = nn.Sequential(Conv(c1_side, c1_side, 3, 2, g=c1_side), Conv(c1_side, inner, 1))
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, *args):
        main, side = x[0], x[1]
        y = list(self.cv1(main).chunk(2, 1))
        y[1] = y[1] + self.gate.tanh() * self.side(side)
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
