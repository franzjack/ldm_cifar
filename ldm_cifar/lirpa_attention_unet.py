from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------
# PRECOMPUTED SINUSOIDAL TIME EMBEDDING
# -------------------------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, max_steps: int = 1000) -> None:
        super().__init__()
        self.dim = dim
        self.max_steps = max_steps

        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half).float() / max(1, half - 1)
        )

        steps = torch.arange(max_steps).float().unsqueeze(1)
        args = steps * freqs.unsqueeze(0)

        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))

        self.register_buffer("embedding", emb, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.embedding[t]


# -------------------------------------------------
# LIRPA-FRIENDLIER CUSTOM SELF-ATTENTION
# -------------------------------------------------
class BoundedSelfAttention2d(nn.Module):
    """
    Explicit 2D self-attention using Linear + matmul + softmax.

    This avoids nn.MultiheadAttention. It may be traceable by auto_LiRPA,
    but softmax attention can still produce loose bounds and high memory cost.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 1,
        logit_clip: float | None = 10.0,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()

        assert channels % num_heads == 0, "channels must be divisible by num_heads"

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.logit_clip = logit_clip

        if use_batchnorm:
            self.norm = nn.BatchNorm2d(channels)
        else:
            self.norm = nn.Identity()

        self.to_q = nn.Linear(channels, channels, bias=False)
        self.to_k = nn.Linear(channels, channels, bias=False)
        self.to_v = nn.Linear(channels, channels, bias=False)
        self.to_out = nn.Linear(channels, channels, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w

        h_in = x

        # [B, C, H, W] -> [B, N, C]
        y = self.norm(x)
        y = y.reshape(b, c, n).transpose(1, 2)

        q = self.to_q(y)
        k = self.to_k(y)
        v = self.to_v(y)

        # [B, N, C] -> [B, heads, N, head_dim]
        q = q.reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # [B, heads, N, N]
        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        if self.logit_clip is not None:
            logits = torch.clamp(logits, -self.logit_clip, self.logit_clip)

        attn = torch.softmax(logits, dim=-1)

        # [B, heads, N, head_dim]
        out = torch.matmul(attn, v)

        # [B, N, C]
        out = out.permute(0, 2, 1, 3).reshape(b, n, c)
        out = self.to_out(out)

        # [B, C, H, W]
        out = out.transpose(1, 2).reshape(b, c, h, w)

        return h_in + out


# -------------------------------------------------
# RESIDUAL BLOCK
# -------------------------------------------------
class ResBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        if use_batchnorm:
            self.norm1 = nn.BatchNorm2d(out_ch)
            self.norm2 = nn.BatchNorm2d(out_ch)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()

        self.time_proj = nn.Linear(time_dim, out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)

        h = h + self.time_proj(t_emb)[:, :, None, None]

        h = self.conv2(h)
        h = self.norm2(h)

        return F.silu(h + self.skip(x))


# -------------------------------------------------
# DOWN BLOCK
# -------------------------------------------------
class DownBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        use_attn: bool = False,
        attn_heads: int = 1,
        attn_logit_clip: float | None = 10.0,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()

        self.res1 = ResBlock(in_ch, out_ch, time_dim, use_batchnorm=use_batchnorm)
        self.res2 = ResBlock(out_ch, out_ch, time_dim, use_batchnorm=use_batchnorm)

        if use_attn:
            self.attn = BoundedSelfAttention2d(
                out_ch,
                num_heads=attn_heads,
                logit_clip=attn_logit_clip,
                use_batchnorm=use_batchnorm,
            )
        else:
            self.attn = nn.Identity()

        self.down = nn.Conv2d(out_ch, out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        x = self.attn(x)

        skip = x
        x = self.down(x)

        return x, skip


# -------------------------------------------------
# UP BLOCK
# -------------------------------------------------
class UpBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        time_dim: int,
        use_attn: bool = False,
        attn_heads: int = 1,
        attn_logit_clip: float | None = 10.0,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()

        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)

        self.res1 = ResBlock(out_ch + skip_ch, out_ch, time_dim, use_batchnorm=use_batchnorm)
        self.res2 = ResBlock(out_ch, out_ch, time_dim, use_batchnorm=use_batchnorm)

        if use_attn:
            self.attn = BoundedSelfAttention2d(
                out_ch,
                num_heads=attn_heads,
                logit_clip=attn_logit_clip,
                use_batchnorm=use_batchnorm,
            )
        else:
            self.attn = nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        x = self.attn(x)
        return x


# -------------------------------------------------
# LATENT UNET WITH OPTIONAL CUSTOM ATTENTION
# -------------------------------------------------
class LatentUNet(nn.Module):
    """
    CIFAR latent UNet for [B, C, 8, 8] inputs.

    Recommended starting configuration:
      - use_mid_attn=True
      - use_down_attn=False
      - use_up_attn=False
      - attn_heads=1 or 2
      - attn_logit_clip=10.0

    This keeps attention only at the bottleneck, which is the cheapest place.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        time_dim: int = 128,
        max_time_steps: int = 1000,
        use_down_attn: bool = False,
        use_mid_attn: bool = True,
        use_up_attn: bool = False,
        attn_heads: int = 1,
        attn_logit_clip: float | None = 10.0,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim, max_steps=max_time_steps),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.in_proj = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # 8 -> 4
        self.down1 = DownBlock(
            base_channels,
            base_channels,
            time_dim,
            use_attn=use_down_attn,
            attn_heads=attn_heads,
            attn_logit_clip=attn_logit_clip,
            use_batchnorm=use_batchnorm,
        )

        # 4 -> 2
        self.down2 = DownBlock(
            base_channels,
            base_channels * 2,
            time_dim,
            use_attn=use_down_attn,
            attn_heads=attn_heads,
            attn_logit_clip=attn_logit_clip,
            use_batchnorm=use_batchnorm,
        )

        self.mid1 = ResBlock(
            base_channels * 2,
            base_channels * 4,
            time_dim,
            use_batchnorm=use_batchnorm,
        )

        if use_mid_attn:
            self.mid_attn = BoundedSelfAttention2d(
                base_channels * 4,
                num_heads=attn_heads,
                logit_clip=attn_logit_clip,
                use_batchnorm=use_batchnorm,
            )
        else:
            self.mid_attn = nn.Identity()

        self.mid2 = ResBlock(
            base_channels * 4,
            base_channels * 4,
            time_dim,
            use_batchnorm=use_batchnorm,
        )

        # 2 -> 4
        self.up2 = UpBlock(
            base_channels * 4,
            base_channels * 2,
            base_channels * 2,
            time_dim,
            use_attn=use_up_attn,
            attn_heads=attn_heads,
            attn_logit_clip=attn_logit_clip,
            use_batchnorm=use_batchnorm,
        )

        # 4 -> 8
        self.up1 = UpBlock(
            base_channels * 2,
            base_channels,
            base_channels,
            time_dim,
            use_attn=use_up_attn,
            attn_heads=attn_heads,
            attn_logit_clip=attn_logit_clip,
            use_batchnorm=use_batchnorm,
        )

        if use_batchnorm:
            self.out_norm = nn.BatchNorm2d(base_channels)
        else:
            self.out_norm = nn.Identity()

        self.out = nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)

        x = self.in_proj(x)

        x, skip1 = self.down1(x, t_emb)
        x, skip2 = self.down2(x, t_emb)

        x = self.mid1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid2(x, t_emb)

        x = self.up2(x, skip2, t_emb)
        x = self.up1(x, skip1, t_emb)

        x = self.out_norm(x)
        x = F.silu(x)

        return self.out(x)