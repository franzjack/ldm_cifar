from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------
# SCHEDULE
# -------------------------------------------------
def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-4, 0.999)


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    out = a.gather(0, t)
    return out.view(t.shape[0], *((1,) * (len(x_shape) - 1)))


# -------------------------------------------------
# MAIN CLASS
# -------------------------------------------------
class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        latent_shape: tuple[int, int, int] = (3, 8, 8),
        timesteps: int = 1000,
        objective: str = "eps",  # "eps" or "v"
    ) -> None:
        super().__init__()

        assert objective in ["eps", "v"], "objective must be 'eps' or 'v'"
        self.objective = objective

        self.model = model
        self.latent_shape = latent_shape
        self.timesteps = timesteps

        # schedule
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # register buffers
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )

    # -------------------------------------------------
    # FORWARD DIFFUSION
    # -------------------------------------------------
    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)

        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    # -------------------------------------------------
    # PREDICTION HELPERS
    # -------------------------------------------------
    def predict_x0_from_eps(self, x_t, t, eps):
        return (
            x_t
            - extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * eps
        ) / extract(self.sqrt_alphas_cumprod, t, x_t.shape)

    def predict_x0_from_v(self, x_t, t, v):
        sqrt_alpha = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alpha = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return sqrt_alpha * x_t - sqrt_one_minus_alpha * v

    def predict_eps_from_v(self, x_t, t, v):
        sqrt_alpha = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alpha = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (v + sqrt_one_minus_alpha * x_t) / sqrt_alpha

    # -------------------------------------------------
    # TRAINING LOSS
    # -------------------------------------------------
    def p_losses(self, x_start: torch.Tensor, t: torch.Tensor):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise=noise)

        model_out = self.model(x_noisy, t)

        if self.objective == "eps":
            target = noise

        elif self.objective == "v":
            sqrt_alpha = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
            sqrt_one_minus_alpha = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            target = sqrt_alpha * noise - sqrt_one_minus_alpha * x_start

        loss = F.mse_loss(model_out, target)

        return loss, {"loss": float(loss.detach().item())}

    # -------------------------------------------------
    # REVERSE STEP (DDPM)
    # -------------------------------------------------
    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, t: torch.Tensor, t_index: int) -> torch.Tensor:
        model_out = self.model(x, t)

        if self.objective == "eps":
            eps = model_out

        elif self.objective == "v":
            eps = self.predict_eps_from_v(x, t, model_out)

        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alpha = extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alpha = extract(self.sqrt_recip_alphas, t, x.shape)

        model_mean = sqrt_recip_alpha * (x - betas_t * eps / sqrt_one_minus_alpha)

        if t_index == 0:
            return model_mean

        noise = torch.randn_like(x)
        var = extract(self.posterior_variance, t, x.shape)

        return model_mean + torch.sqrt(var) * noise

    # -------------------------------------------------
    # SAMPLING (DDPM)
    # -------------------------------------------------
    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        x = torch.randn((n, *self.latent_shape), device=device)

        for i in reversed(range(self.timesteps)):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t, i)

        return x

    # -------------------------------------------------
    # SAMPLING DDIM
    # -------------------------------------------------

    
    def ddim_sample(
        self,
        n: int,
        device: torch.device,
        ddim_steps: int = 10,
        eta: float = 0.0,
        timesteps: list[int] | None = None,
    ):
        """
        Deterministic DDIM sampling (eta=0 → deterministic)
        Supports both eps and v objectives.
        """

        # initial noise
        x = torch.randn((n, *self.latent_shape), device=device)

        # build timestep schedule
        if timesteps is None:
            ts = torch.linspace(0, self.timesteps - 1, steps=ddim_steps)
            ts = torch.round(ts).long()
            ts = torch.unique(ts, sorted=True)
        else:
            ts = torch.tensor(timesteps, device=device).long()
            ts = torch.unique(ts.clamp(0, self.timesteps - 1), sorted=True)

        # reverse order
        ts = ts.flip(0)

        for i in range(len(ts)):
            t_int = ts[i].item()
            t = torch.full((n,), t_int, device=device, dtype=torch.long)

            model_out = self.model(x, t)

            # --- convert model output ---
            if self.objective == "eps":
                eps = model_out

            elif self.objective == "v":
                sqrt_alpha = extract(self.sqrt_alphas_cumprod, t, x.shape)
                sqrt_one_minus_alpha = extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
                eps = (model_out + sqrt_one_minus_alpha * x) / sqrt_alpha

            # current alpha
            alpha_t = extract(self.alphas_cumprod, t, x.shape)

            # previous alpha
            if i < len(ts) - 1:
                prev_t = torch.full((n,), ts[i + 1].item(), device=device, dtype=torch.long)
                alpha_prev = extract(self.alphas_cumprod, prev_t, x.shape)
            else:
                alpha_prev = torch.ones_like(alpha_t)

            # predict x0
            x0 = (x - torch.sqrt(1 - alpha_t) * eps) / torch.sqrt(alpha_t)

            # DDIM update
            if eta == 0.0:
                # deterministic
                x = (
                    torch.sqrt(alpha_prev) * x0
                    + torch.sqrt(1 - alpha_prev) * eps
                )
            else:
                # stochastic DDIM (optional)
                sigma = (
                    eta
                    * torch.sqrt((1 - alpha_prev) / (1 - alpha_t))
                    * torch.sqrt(1 - alpha_t / alpha_prev)
                )
                noise = torch.randn_like(x)

                x = (
                    torch.sqrt(alpha_prev) * x0
                    + torch.sqrt(1 - alpha_prev - sigma**2) * eps
                    + sigma * noise
                )

        return x