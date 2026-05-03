from __future__ import annotations

import argparse
import os

import torch
from torch.optim import AdamW
from tqdm import tqdm

from ldm_cifar.data import make_dataloaders
from ldm_cifar.utils import AverageMeter, count_parameters, ensure_dir, save_image_grid, set_seed



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VAE for CIFAR-10 latent diffusion")
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--vae-type", type=str, default = "lirpa")
    parser.add_argument("--save-dir", type=str, default="./checkpoints")
    parser.add_argument("--sample-dir", type=str, default="./samples_vae")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--latent-channels", type=int, default=3)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--subset-classes", nargs="*", default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model, loader, device: torch.device, kl_weight: float, sample_dir: str, epoch: int) -> float:
    model.eval()
    meter = AverageMeter()
    first_batch = None
    for x, _ in loader:
        x = x.to(device)
        recon, mu, logvar, _ = model(x)
        loss, _ = model.loss_function(x, recon, mu, logvar, kl_weight)
        meter.update(loss.item(), x.size(0))
        if first_batch is None:
            first_batch = (x[:32], recon[:32])

    if first_batch is not None:
        x, recon = first_batch
        comparison = torch.cat([x, recon], dim=0)
        save_image_grid(comparison, os.path.join(sample_dir, f"recon_epoch_{epoch:03d}.png"), nrow=8)
    return meter.avg


def main() -> None:
    args = parse_args()
    set_seed(args.seed)



    if args.vae_type == "default":
        from ldm_cifar.vae import VAE
    elif args.vae_type == "lirpa":
        from ldm_cifar.lirpa_vae import VAE
    elif args.vae_type == "att_lirpa":
        from ldm_cifar.lirpa_attention_vae import VAE
    else:
        raise ValueError(f"Unknown VAE type: {args.vae_type}")
    
    args.save_dir = os.path.join(args.save_dir, args.vae_type)
    args.sample_dir = os.path.join(args.sample_dir, args.vae_type)
    ensure_dir(args.save_dir)
    ensure_dir(args.sample_dir)

    ensure_dir(args.save_dir)
    ensure_dir(args.sample_dir)

    device = torch.device(args.device)
    train_loader, test_loader = make_dataloaders(
        args.data_root, args.batch_size, args.num_workers, args.subset_classes
    )

    model = VAE(base_channels=args.base_channels, latent_channels=args.latent_channels).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"VAE parameters: {count_parameters(model):,}")
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        meter = AverageMeter()
        progress = tqdm(train_loader, desc=f"[VAE] Epoch {epoch}/{args.epochs}")
        for x, _ in progress:
            x = x.to(device)
            recon, mu, logvar, _ = model(x)
            loss, stats = VAE.loss_function(x, recon, mu, logvar, args.kl_weight)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            meter.update(loss.item(), x.size(0))
            progress.set_postfix(loss=f"{meter.avg:.4f}", recon=f"{stats['recon_loss']:.4f}", kl=f"{stats['kl_loss']:.4f}")

        val_loss = evaluate(model, test_loader, device, args.kl_weight, args.sample_dir, epoch)
        ckpt = {
            "model": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "val_loss": val_loss,
        }
        torch.save(ckpt, os.path.join(args.save_dir, "vae_last.pt"))
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, os.path.join(args.save_dir, "vae_best.pt"))
        print(f"Epoch {epoch}: train_loss={meter.avg:.4f} val_loss={val_loss:.4f}")


if __name__ == "__main__":
    main()
