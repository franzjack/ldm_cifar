from __future__ import annotations

import argparse
import os

import torch
from torch.optim import AdamW
from tqdm import tqdm

from ldm_cifar.data import make_dataloaders
from ldm_cifar.diffusion import GaussianDiffusion
from ldm_cifar.ema import EMA
from ldm_cifar.unet import LatentUNet
from ldm_cifar.utils import AverageMeter, count_parameters, ensure_dir, save_image_grid, set_seed
from ldm_cifar.vae import VAE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train unconditional latent diffusion model for CIFAR-10")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--save-dir", type=str, default="./checkpoints")
    parser.add_argument("--sample-dir", type=str, default="./samples_ldm")
    parser.add_argument("--vae-checkpoint", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--latent-channels", type=int, default=3)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--subset-classes", nargs="*", default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def encode_latents(vae: VAE, x: torch.Tensor) -> torch.Tensor:
    mu, logvar = vae.encode(x)
    return mu


@torch.no_grad()
def sample_and_save(diffusion: GaussianDiffusion, vae: VAE, device: torch.device, path: str, num_samples: int = 64) -> None:
    diffusion.eval()
    vae.eval()
    latents = diffusion.sample(num_samples, device=device)
    images = vae.decode(latents).clamp(-1.0, 1.0)
    save_image_grid(images, path, nrow=8)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.save_dir)
    ensure_dir(args.sample_dir)

    device = torch.device(args.device)
    train_loader, _ = make_dataloaders(args.data_root, args.batch_size, args.num_workers, args.subset_classes)

    vae = VAE(base_channels=args.base_channels, latent_channels=args.latent_channels).to(device)
    vae_ckpt = torch.load(args.vae_checkpoint, map_location=device)
    vae.load_state_dict(vae_ckpt["model"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    denoiser = LatentUNet(in_channels=args.latent_channels, base_channels=args.base_channels).to(device)
    diffusion = GaussianDiffusion(denoiser, latent_shape=(args.latent_channels, 8, 8), timesteps=args.diffusion_steps).to(device)
    ema = EMA(diffusion, decay=args.ema_decay)
    optimizer = AdamW(diffusion.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"Denoiser parameters: {count_parameters(denoiser):,}")
    best_train = float("inf")

    for epoch in range(1, args.epochs + 1):
        diffusion.train()
        meter = AverageMeter()
        progress = tqdm(train_loader, desc=f"[LDM] Epoch {epoch}/{args.epochs}")
        for x, _ in progress:
            x = x.to(device)
            with torch.no_grad():
                z = encode_latents(vae, x)

            t = torch.randint(0, args.diffusion_steps, (z.size(0),), device=device).long()
            loss, stats = diffusion.p_losses(z, t)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            optimizer.step()
            ema.update(diffusion)

            meter.update(loss.item(), x.size(0))
            progress.set_postfix(loss=f"{meter.avg:.4f}")

        ckpt = {
            "model": diffusion.state_dict(),
            "ema_model": ema.ema_model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "train_loss": meter.avg,
        }
        torch.save(ckpt, os.path.join(args.save_dir, "ldm_last.pt"))
        if meter.avg < best_train:
            best_train = meter.avg
            torch.save(ckpt, os.path.join(args.save_dir, "ldm_ema_best.pt"))

        sample_and_save(ema.ema_model, vae, device, os.path.join(args.sample_dir, f"samples_epoch_{epoch:03d}.png"))
        print(f"Epoch {epoch}: train_loss={meter.avg:.4f}")


if __name__ == "__main__":
    main()
