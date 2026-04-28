from __future__ import annotations

import argparse
import math
import os

import torch
from torchvision.utils import make_grid, save_image

from ldm_cifar.diffusion import GaussianDiffusion
from ldm_cifar.utils import ensure_dir, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample from unconditional CIFAR-10 latent diffusion model and compare against random VAE latent sampling"
    )
    parser.add_argument("--vae-checkpoint", type=str, required=True)
    parser.add_argument("--ldm-checkpoint", type=str, required=True)
    parser.add_argument("--save-dir", type=str, default="./generated_samples")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="If not set, uses grid_rows * grid_cols")
    parser.add_argument("--grid-rows", type=int, default=8,
                        help="Number of rows per block")
    parser.add_argument("--grid-cols", type=int, default=8,
                        help="Number of columns per block")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--latent-channels", type=int, default=3)
    parser.add_argument("--latent-size", type=int, default=8,
                        help="Spatial size of latent, e.g. 8 for 8x8x3")
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--objective", type=str, default="eps", choices=["eps", "v"],
                        help="Prediction target used during LDM training")
    parser.add_argument("--model-type", type=str, default="default", choices=["default", "lirpa"],
                        help="Model family used during training")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def to_display_range(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1.0, 1.0) + 1.0) / 2.0


@torch.no_grad()
def compare_diffusion_vs_random_latent(
    vae: VAE,
    diffusion: GaussianDiffusion,
    device: torch.device,
    num_samples: int,
    latent_shape: tuple[int, int, int],
    grid_rows: int,
    grid_cols: int,
    out_path: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Saves a comparison grid with:
      - top block: diffusion latent -> decoder
      - bottom block: random Gaussian latent -> same decoder

    Each block has shape [grid_rows x grid_cols].
    """
    vae.eval()
    diffusion.eval()

    if num_samples != grid_rows * grid_cols:
        raise ValueError(
            f"num_samples ({num_samples}) must equal grid_rows * grid_cols "
            f"({grid_rows} * {grid_cols} = {grid_rows * grid_cols})"
        )

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    # Diffusion samples
    z_diff = diffusion.sample(num_samples, device=device)
    x_diff = vae.decode(z_diff)

    # Random Gaussian latent samples
    z_rand = torch.randn(num_samples, *latent_shape, device=device, generator=generator)
    x_rand = vae.decode(z_rand)

    x_diff = to_display_range(x_diff)
    x_rand = to_display_range(x_rand)

    # Build two separate grids, then stack vertically
    grid_diff = make_grid(x_diff, nrow=grid_cols, padding=2)
    grid_rand = make_grid(x_rand, nrow=grid_cols, padding=2)

    comparison_grid = torch.cat([grid_diff, grid_rand], dim=1)  # vertical stack
    save_image(comparison_grid, out_path)

    return x_diff, x_rand


@torch.no_grad()
def save_diffusion_only_grid(
    vae: VAE,
    diffusion: GaussianDiffusion,
    device: torch.device,
    num_samples: int,
    grid_cols: int,
    out_path: str,
) -> torch.Tensor:
    vae.eval()
    diffusion.eval()

    latents = diffusion.sample(num_samples, device=device)
    images = vae.decode(latents)
    images = to_display_range(images)

    grid = make_grid(images, nrow=grid_cols, padding=2)
    save_image(grid, out_path)
    return images


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.save_dir)

    device = torch.device(args.device)

    if args.model_type == "lirpa":
        from ldm_cifar.lirpa_unet import LatentUNet
        from ldm_cifar.lirpa_vae import VAE
    else:
        from ldm_cifar.unet import LatentUNet
        from ldm_cifar.vae import VAE

    if args.num_samples is None:
        args.num_samples = args.grid_rows * args.grid_cols

    if args.num_samples != args.grid_rows * args.grid_cols:
        raise ValueError(
            f"--num-samples must equal --grid-rows * --grid-cols.\n"
            f"Got num_samples={args.num_samples}, "
            f"grid_rows={args.grid_rows}, grid_cols={args.grid_cols}, "
            f"product={args.grid_rows * args.grid_cols}."
        )

    # Load VAE
    vae = VAE(
        base_channels=args.base_channels,
        latent_channels=args.latent_channels,
    ).to(device)

    vae_ckpt = torch.load(args.vae_checkpoint, map_location=device)
    vae.load_state_dict(vae_ckpt["model"])
    vae.eval()

    # Load latent diffusion model
    denoiser = LatentUNet(
        in_channels=args.latent_channels,
        base_channels=args.base_channels,
    ).to(device)

    diffusion = GaussianDiffusion(
        denoiser,
        latent_shape=(args.latent_channels, args.latent_size, args.latent_size),
        timesteps=args.diffusion_steps,
        objective=args.objective,
    ).to(device)

    ldm_ckpt = torch.load(args.ldm_checkpoint, map_location=device)
    state = ldm_ckpt.get("ema_model", ldm_ckpt["model"])
    diffusion.load_state_dict(state)
    diffusion.eval()

    # Save diffusion-only grid
    diffusion_grid_path = os.path.join(args.save_dir, "generated_grid.png")
    save_diffusion_only_grid(
        vae=vae,
        diffusion=diffusion,
        device=device,
        num_samples=args.num_samples,
        grid_cols=args.grid_cols,
        out_path=diffusion_grid_path,
    )
    print(f"Saved diffusion samples to: {diffusion_grid_path}")

    # Save comparison grid
    comparison_grid_path = os.path.join(args.save_dir, "comparison_diffusion_vs_random.png")
    compare_diffusion_vs_random_latent(
        vae=vae,
        diffusion=diffusion,
        device=device,
        num_samples=args.num_samples,
        latent_shape=(args.latent_channels, args.latent_size, args.latent_size),
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        out_path=comparison_grid_path,
        seed=args.seed,
    )
    print(f"Saved comparison grid to: {comparison_grid_path}")
    print("Top block: diffusion + decoder")
    print("Bottom block: random latent + decoder")


if __name__ == "__main__":
    main()
