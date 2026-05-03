from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------
# LIRPA-FRIENDLIER CUSTOM SELF-ATTENTION
# -------------------------------------------------
class BoundedSelfAttention2d(nn.Module):
    """
    Explicit 2D self-attention using Linear + matmul + softmax.

    This avoids nn.MultiheadAttention and keeps the graph more explicit.
    It is intended for experimentation with auto_LiRPA compatibility.

    Note:
        Even if this is traceable, attention can still give loose bounds.
        In this VAE, attention is placed only in the encoder, which is not
        part of the final generation/verification path if you verify:

            z_T -> deterministic DDIM -> decoder -> classifier
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 1,
        logit_clip: float | None = 10.0,
    ) -> None:
        super().__init__()

        if channels % num_heads != 0:
            raise ValueError(
                f"channels={channels} must be divisible by num_heads={num_heads}"
            )

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.logit_clip = logit_clip

        self.to_q = nn.Linear(channels, channels, bias=False)
        self.to_k = nn.Linear(channels, channels, bias=False)
        self.to_v = nn.Linear(channels, channels, bias=False)
        self.to_out = nn.Linear(channels, channels, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w

        residual = x

        # [B, C, H, W] -> [B, N, C]
        y = x.reshape(b, c, n).transpose(1, 2)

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

        return residual + out


# -------------------------------------------------
# RESIDUAL BLOCK
# -------------------------------------------------
class ResBlock(nn.Module):
    """
    Simple residual block without normalization.

    This is intentionally conservative for LiRPA compatibility.
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = F.relu(h)

        h = self.conv2(h)

        return F.relu(h + self.skip(x))


# -------------------------------------------------
# ENCODER
# -------------------------------------------------
class Encoder(nn.Module):
    """
    CIFAR-10 encoder.

    Input:
        [B, 3, 32, 32]

    Output:
        mu, logvar with shape [B, latent_channels, 8, 8]

    Attention is used only at the 8x8 bottleneck.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        latent_channels: int = 3,
        use_attention: bool = True,
        attn_heads: int = 1,
        attn_logit_clip: float | None = 10.0,
    ) -> None:
        super().__init__()

        bottleneck_channels = base_channels * 4

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            ResBlock(base_channels, base_channels),

            # 32 -> 16
            nn.Conv2d(
                base_channels,
                base_channels * 2,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            ResBlock(base_channels * 2, base_channels * 2),

            # 16 -> 8
            nn.Conv2d(
                base_channels * 2,
                bottleneck_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            ResBlock(bottleneck_channels, bottleneck_channels),
            ResBlock(bottleneck_channels, bottleneck_channels),

            BoundedSelfAttention2d(
                channels=bottleneck_channels,
                num_heads=attn_heads,
                logit_clip=attn_logit_clip,
            )
            if use_attention
            else nn.Identity(),

            ResBlock(bottleneck_channels, bottleneck_channels),
        )

        self.to_mu = nn.Conv2d(
            bottleneck_channels,
            latent_channels,
            kernel_size=3,
            padding=1,
        )

        self.to_logvar = nn.Conv2d(
            bottleneck_channels,
            latent_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)

        mu = self.to_mu(h)
        logvar = self.to_logvar(h).clamp(-20.0, 4.0)

        return mu, logvar


# -------------------------------------------------
# DECODER
# -------------------------------------------------
class Decoder(nn.Module):
    """
    CIFAR-10 decoder.

    Input:
        [B, latent_channels, 8, 8]

    Output:
        [B, 3, 32, 32]

    No attention is used here, because the decoder is part of the final
    LiRPA verification path.
    """

    def __init__(
        self,
        out_channels: int = 3,
        base_channels: int = 64,
        latent_channels: int = 3,
    ) -> None:
        super().__init__()

        bottleneck_channels = base_channels * 4

        self.net = nn.Sequential(
            nn.Conv2d(
                latent_channels,
                bottleneck_channels,
                kernel_size=3,
                padding=1,
            ),
            ResBlock(bottleneck_channels, bottleneck_channels),
            ResBlock(bottleneck_channels, bottleneck_channels),

            # 8 -> 16
            nn.ConvTranspose2d(
                bottleneck_channels,
                base_channels * 2,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            ResBlock(base_channels * 2, base_channels * 2),

            # 16 -> 32
            nn.ConvTranspose2d(
                base_channels * 2,
                base_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            ResBlock(base_channels, base_channels),

            nn.Conv2d(
                base_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# -------------------------------------------------
# VAE
# -------------------------------------------------
class VAE(nn.Module):
    """
    VAE with an 8x8xC latent space.

    The encoder may use bottleneck attention.
    The decoder remains attention-free for LiRPA-oriented experiments.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        latent_channels: int = 3,
        encoder_attention: bool = True,
        encoder_attn_heads: int = 1,
        encoder_attn_logit_clip: float | None = 10.0,
    ) -> None:
        super().__init__()

        self.latent_channels = latent_channels

        self.encoder = Encoder(
            in_channels=in_channels,
            base_channels=base_channels,
            latent_channels=latent_channels,
            use_attention=encoder_attention,
            attn_heads=encoder_attn_heads,
            attn_logit_clip=encoder_attn_logit_clip,
        )

        self.decoder = Decoder(
            out_channels=in_channels,
            base_channels=base_channels,
            latent_channels=latent_channels,
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z

    @staticmethod
    def loss_function(
        x: torch.Tensor,
        recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        kl_weight: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        recon_loss = F.mse_loss(recon, x)

        kl_loss = -0.5 * torch.mean(
            1.0 + logvar - mu.pow(2) - logvar.exp()
        )

        loss = recon_loss + kl_weight * kl_loss

        stats = {
            "loss": float(loss.detach().item()),
            "recon_loss": float(recon_loss.detach().item()),
            "kl_loss": float(kl_loss.detach().item()),
        }

        return loss, stats