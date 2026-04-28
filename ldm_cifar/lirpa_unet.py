from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# SAFE SINUSOIDAL EMBEDDING
# ----------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, max_steps: int = 1000):
        super().__init__()
        self.dim = dim

        half = dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half) / max(1, half - 1)
        )

        t = torch.arange(max_steps).float().unsqueeze(1)
        args = t * freqs.unsqueeze(0)

        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))

        self.register_buffer("emb", emb)  # (T, dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.emb[t]


# ----------------------------
# RESBLOCK (LiRPA-safe)
# ----------------------------
class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(out_ch)

        self.time_proj = nn.Linear(time_dim, out_ch)

        self.skip = (
            nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)

        h = h + self.time_proj(t_emb)[:, :, None, None]

        h = self.conv2(h)
        h = self.norm2(h)

        return F.silu(h + self.skip(x))


# ----------------------------
# DOWN BLOCK
# ----------------------------
class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, time_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_dim)
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)

    def forward(self, x, t_emb):
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        skip = x
        x = self.down(x)
        return x, skip


# ----------------------------
# UP BLOCK
# ----------------------------
class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, time_dim: int):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)

        self.res1 = ResBlock(out_ch + skip_ch, out_ch, time_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_dim)

    def forward(self, x, skip, t_emb):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        return x


# ----------------------------
# FULL UNET
# ----------------------------
class LatentUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        time_dim: int = 128,
    ):
        super().__init__()

        # time embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # input
        self.in_proj = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # encoder
        self.down1 = DownBlock(base_channels, base_channels, time_dim)       # 8 → 4
        self.down2 = DownBlock(base_channels, base_channels * 2, time_dim)   # 4 → 2

        # bottleneck
        self.mid1 = ResBlock(base_channels * 2, base_channels * 4, time_dim)
        self.mid2 = ResBlock(base_channels * 4, base_channels * 4, time_dim)

        # decoder
        self.up2 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2, time_dim)
        self.up1 = UpBlock(base_channels * 2, base_channels, base_channels, time_dim)

        # output
        self.out_norm = nn.BatchNorm2d(base_channels)
        self.out = nn.Conv2d(base_channels, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)

        x = self.in_proj(x)

        x, skip1 = self.down1(x, t_emb)
        x, skip2 = self.down2(x, t_emb)

        x = self.mid1(x, t_emb)
        x = self.mid2(x, t_emb)

        x = self.up2(x, skip2, t_emb)
        x = self.up1(x, skip1, t_emb)

        x = self.out_norm(x)
        x = F.silu(x)

        return self.out(x)