from __future__ import annotations

import argparse
import os

import torch
from torch.optim import AdamW
from tqdm import tqdm

from ldm_cifar.data import make_dataloaders
from ldm_cifar.diffusion import GaussianDiffusion
from ldm_cifar.ema import EMA

from ldm_cifar.utils import AverageMeter, count_parameters, ensure_dir, save_image_grid, set_seed



# -------------------------------------------------
# ARGUMENTS
# -------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train unconditional latent diffusion model for CIFAR-10"
    )

    # paths
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--save-dir", type=str, default="./checkpoints")
    parser.add_argument("--diff-type", type=str, default="lirpa")
    parser.add_argument("--vae-type", type=str, default="lirpa")
    parser.add_argument("--sample-dir", type=str, default="./samples_ldm")
    parser.add_argument("--vae-checkpoint", type=str, required=True)

    # training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    # model
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--latent-channels", type=int, default=3)

    # diffusion
    parser.add_argument("--diffusion-steps", type=int, default=64)
    parser.add_argument(
        "--objective",
        type=str,
        default="v",
        choices=["eps", "v"],
        help="Prediction target: eps (noise) or v (velocity)",
    )

    # DDIM sampling
    parser.add_argument("--use-ddim", action="store_true")
    parser.add_argument("--ddim-steps", type=int, default=10)
    parser.add_argument("--ddim-eta", type=float, default=0.0)
    parser.add_argument("--ddim-timesteps", nargs="*", type=int, default=None)

    # EMA
    parser.add_argument("--ema-decay", type=float, default=0.999)

    # dataset subset
    parser.add_argument("--subset-classes", nargs="*", default=None)

    # device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    return parser.parse_args()


# -------------------------------------------------
# LATENT ENCODING
# -------------------------------------------------
@torch.no_grad()
def encode_latents(vae, x: torch.Tensor) -> torch.Tensor:
    mu, _ = vae.encode(x)
    return mu


# -------------------------------------------------
# SAMPLING
# -------------------------------------------------
@torch.no_grad()
def sample_and_save(
    diffusion: GaussianDiffusion,
    vae,
    device: torch.device,
    path: str,
    args,
    num_samples: int = 64,
) -> None:
    diffusion.eval()
    vae.eval()

    if args.use_ddim:
        latents = diffusion.ddim_sample(
            num_samples,
            device=device,
            ddim_steps=args.ddim_steps,
            eta=args.ddim_eta,
            timesteps=args.ddim_timesteps,
        )
    else:
        latents = diffusion.sample(num_samples, device=device)

    images = vae.decode(latents).clamp(-1.0, 1.0)
    save_image_grid(images, path, nrow=8)


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.save_dir = os.path.join(args.save_dir, args.vae_type, args.diff_type, f"{args.objective}_{args.diffusion_steps}_steps")
    args.sample_dir = os.path.join(args.sample_dir, args.vae_type, args.diff_type, f"{args.objective}_{args.diffusion_steps}_steps")
    ensure_dir(args.save_dir)
    ensure_dir(args.sample_dir)

    device = torch.device(args.device)


    # data
    train_loader, _ = make_dataloaders(
        args.data_root,
        args.batch_size,
        args.num_workers,
        args.subset_classes,
    )

    if args.diff_type == "lirpa":
        from ldm_cifar.lirpa_unet import LatentUNet
    elif args.diff_type == "default":
        from ldm_cifar.unet import LatentUNet

    elif args.diff_type == "att_lirpa":
        from ldm_cifar.lirpa_attention_unet import LatentUNet

    else:

        raise ValueError(f"Unknown diffusion type: {args.diff_type}")
    
    if args.vae_type == "lirpa":

        from ldm_cifar.lirpa_vae import VAE
    elif args.vae_type == "default":

        from ldm_cifar.vae import VAE
    elif args.vae_type == "att_lirpa":
        from ldm_cifar.lirpa_vae import VAE
    else:

        raise ValueError(f"Unknown VAE type: {args.vae_type}")

    # VAE (frozen)
    vae = VAE(
        base_channels=args.base_channels,
        latent_channels=args.latent_channels,
    ).to(device)

    vae_path = os.path.join(args.vae_checkpoint, args.vae_type, "vae_best.pt")

    vae_ckpt = torch.load(vae_path, map_location=device)
    vae.load_state_dict(vae_ckpt["model"])
    vae.eval()

    for p in vae.parameters():
        p.requires_grad_(False)

    # diffusion model
    denoiser = LatentUNet(
        in_channels=args.latent_channels,
        base_channels=args.base_channels,
    ).to(device)

    diffusion = GaussianDiffusion(
        denoiser,
        latent_shape=(args.latent_channels, 8, 8),
        timesteps=args.diffusion_steps,
        objective=args.objective,  # ← FIXED
    ).to(device)

    print(f"Diffusion objective: {args.objective}")

    ema = EMA(diffusion, decay=args.ema_decay)
    optimizer = AdamW(diffusion.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"Denoiser parameters: {count_parameters(denoiser):,}")

    best_train = float("inf")

    # -------------------------------------------------
    # TRAIN LOOP
    # -------------------------------------------------
    for epoch in range(1, args.epochs + 1):
        diffusion.train()
        meter = AverageMeter()

        progress = tqdm(train_loader, desc=f"[LDM] Epoch {epoch}/{args.epochs}")

        for x, _ in progress:
            x = x.to(device)

            with torch.no_grad():
                z = encode_latents(vae, x)

            t = torch.randint(
                0,
                args.diffusion_steps,
                (z.size(0),),
                device=device,
            ).long()

            loss, _ = diffusion.p_losses(z, t)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
            optimizer.step()
            ema.update(diffusion)

            meter.update(loss.item(), x.size(0))
            progress.set_postfix(loss=f"{meter.avg:.4f}")

        # save checkpoint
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

        # sample
        sample_and_save(
            ema.ema_model,
            vae,
            device,
            os.path.join(args.sample_dir, f"samples_epoch_{epoch:03d}.png"),
            args,
        )

        print(f"Epoch {epoch}: train_loss={meter.avg:.4f}")


if __name__ == "__main__":
    main()