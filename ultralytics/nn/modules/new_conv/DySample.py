"""DySample-style content-aware dyadic upsampling (改进点 1：上采样).

Reference idea: Learning to Upsample by Learning to Sample (DySample, ICCV 2023).
Compact re-implementation of the sampling variant:

  * a single 1x1 convolution on the INPUT (low-resolution) feature map predicts
    2 * groups * scale**2 offsets (dx, dy) at the input resolution;
  * the output is produced by bilinear grid-sampling of the input at
    (identity output grid + predicted offset), i.e. the sampling positions are
    content dependent instead of only the interpolation weights;
  * the offset convolution is zero-initialised, so at step 0 the module is exactly
    bilinear upsampling -> it can never start worse than nn.Upsample.

Cost @640: c1=128, groups=4, scale=2 -> one 1x1 conv of 32 output channels over
40x40 = 6.5 MMACs (0.013 GFLOPs) and 4 224 parameters, so replacing the two
nn.Upsample calls in the neck costs about 8k parameters and 0.03 GFLOPs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("DySample",)


class DySample(nn.Module):
    """Content-aware upsampler (bilinear baseline + learnable sampling offsets)."""

    def __init__(self, c1: int, scale: int = 2, groups: int = 4):
        super().__init__()
        c1, scale, groups = int(c1), int(scale), int(groups)
        assert c1 % groups == 0, "DySample: channels not divisible by groups"
        self.scale, self.groups = scale, groups
        self.offset = nn.Conv2d(c1, 2 * groups * scale * scale, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self._grid_key = None
        self._grid = None

    def _base_grid(self, h, w, dtype, device):
        """Identity output grid: one (h, w, 2) map per sub-pixel position."""
        s = self.scale
        key = (h, w, s, str(device))
        if self._grid_key != key:
            ar = torch.arange(h, dtype=torch.float32) * s
            ac = torch.arange(w, dtype=torch.float32) * s
            grids = []
            for i in range(s):
                y = (2.0 * (ar + i) + 1.0) / (h * s) - 1.0
                for j in range(s):
                    x = (2.0 * (ac + j) + 1.0) / (w * s) - 1.0
                    yy, xx = torch.meshgrid(y, x, indexing="ij")
                    grids.append(torch.stack((xx, yy), dim=-1))
            self._grid = torch.stack(grids, dim=0)
            self._grid_key = key
        return self._grid.to(device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        s, g = self.scale, self.groups
        cg = c // g
        off = self.offset(x).view(b, g, s * s, 2, h, w).permute(0, 2, 1, 4, 5, 3)
        base = self._base_grid(h, w, x.dtype, x.device).unsqueeze(0).unsqueeze(2)
        grid = (base + off).permute(0, 2, 1, 3, 4, 5).reshape(b * g * s * s, h, w, 2)
        xin = x.view(b, g, cg, h, w).unsqueeze(2).expand(b, g, s * s, cg, h, w)
        xin = xin.reshape(b * g * s * s, cg, h, w)
        out = F.grid_sample(xin, grid, mode="bilinear", padding_mode="border", align_corners=False)
        out = out.view(b, g, s * s, cg, h, w).permute(0, 1, 3, 2, 4, 5).reshape(b, c * s * s, h, w)
        return F.pixel_shuffle(out, s)
