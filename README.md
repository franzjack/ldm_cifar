# CIFAR-10 Latent Diffusion

This repository contains a compact PyTorch implementation of an unconditional latent diffusion model for CIFAR-10. The model first learns a small VAE latent space and then trains a denoising diffusion model over latents instead of pixels.

Alongside the standard implementation, the repo also includes LiRPA-friendly VAE and U-Net variants intended to work with `auto_LiRPA`-style neural network verification. The diffusion code supports both common prediction targets:

- `eps`: the network predicts the added Gaussian noise
- `v`: the network predicts velocity, selected with `--objective v`

The default latent shape is `3 x 8 x 8`.

## What is inside

```text
.
├── train_vae.py          # train the CIFAR-10 VAE
├── train_ldm.py          # older/default LDM training entry point
├── train_lirpa_ldm.py    # unified LDM training script for default and LiRPA models
├── sample.py             # generate images from a trained VAE + LDM
├── prod_*.sh             # SLURM launch scripts used for longer runs
└── ldm_cifar/
    ├── vae.py            # standard VAE
    ├── unet.py           # standard latent denoiser
    ├── lirpa_vae.py      # LiRPA-compatible VAE
    ├── lirpa_unet.py     # LiRPA-compatible latent denoiser
    ├── diffusion.py      # DDPM/DDIM diffusion logic, eps/v objectives
    ├── data.py           # CIFAR-10 dataloaders and optional class subsets
    ├── ema.py
    └── utils.py
```

## Setup

Install the basic dependencies:

```bash
pip install -r requirements.txt
```

The dataloader expects CIFAR-10 to already exist under `--data-root`; it currently uses `download=False`.

## Training

First train the VAE:

```bash
python train_vae.py \
  --data-root ./data \
  --epochs 80 \
  --batch-size 256
```

Then train a latent diffusion model. The newer script is usually the most convenient because it can train either the standard model or the LiRPA-compatible one, and it exposes the diffusion objective directly.

Standard model, velocity prediction:

```bash
python train_lirpa_ldm.py \
  --data-root ./data \
  --vae-checkpoint ./checkpoints/vae_best.pt \
  --model_type default \
  --objective v \
  --diffusion-steps 128 \
  --epochs 150
```

LiRPA-compatible model, velocity prediction:

```bash
python train_lirpa_ldm.py \
  --data-root ./data \
  --vae-checkpoint ./checkpoints/lirpa_vae_best.pt \
  --model_type lirpa \
  --objective v \
  --diffusion-steps 256 \
  --epochs 200
```

For noise prediction, use `--objective eps` instead.

Checkpoints are written under:

```text
checkpoints/<model_type>/<objective>_<diffusion_steps>_steps/
```

Samples produced during training follow the same layout under `samples_ldm/`.

## Sampling

Generate images from a trained model:

```bash
python sample.py \
  --vae-checkpoint ./checkpoints/vae_best.pt \
  --ldm-checkpoint ./checkpoints/default/v_128_steps/ldm_ema_best.pt \
  --model-type default \
  --objective v \
  --diffusion-steps 128 \
  --num-samples 64 \
  --grid-rows 8 \
  --grid-cols 8
```

`sample.py` saves a normal generated grid and a comparison grid against random Gaussian VAE latents.

## Class subsets

All training scripts support optional CIFAR-10 class subsets:

```bash
python train_vae.py --subset-classes airplane automobile ship truck
python train_lirpa_ldm.py --subset-classes airplane automobile ship truck
```

This is useful for quick experiments before training on the full dataset.

## Notes

- Images are normalized to `[-1, 1]`.
- The VAE encodes CIFAR-10 images into latents of shape `[B, 3, 8, 8]`.
- The diffusion model is unconditional.
- EMA checkpoints are saved and are the preferred choice for sampling.
- `ldm_cifar/diffusion.py` contains both DDPM sampling and a DDIM sampler.
- The LiRPA modules avoid or replace some layers that are awkward for verification, while keeping the same high-level VAE/LDM pipeline.

This is a research/experimentation codebase rather than a benchmark-tuned CIFAR-10 generator. The goal is to keep the latent diffusion pipeline clear while making it possible to study verification-friendly variants of the same model.
