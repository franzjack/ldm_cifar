# CIFAR-10 Latent Diffusion Model (Unconditional, 8x8x3 latent)

This project implements a clean, multi-file PyTorch latent diffusion pipeline for unconditional generation on CIFAR-10.

## Design goals

- unconditional generation only
- stronger compression than the reference repo you showed
- VAE latent bottleneck fixed to **8x8x3**
- diffusion trained in latent space, then decoded back to image space
- optional restriction to a subset of CIFAR-10 classes for an easier first proof of concept

## Project structure

```text
ldm_cifar_project/
├── requirements.txt
├── README.md
├── train_vae.py
├── train_ldm.py
├── sample.py
└── ldm_cifar/
    ├── __init__.py
    ├── data.py
    ├── diffusion.py
    ├── ema.py
    ├── unet.py
    ├── utils.py
    └── vae.py
```

## Recommended workflow

### 1. Train the VAE

```bash
python train_vae.py --data-root ./data --epochs 80 --batch-size 256 --latent-channels 3
```

### 2. Train the latent diffusion model

```bash
python train_ldm.py --data-root ./data --vae-checkpoint ./checkpoints/vae_best.pt --epochs 200 --batch-size 256
```

### 3. Sample from the trained LDM

```bash
python sample.py --vae-checkpoint ./checkpoints/vae_best.pt --ldm-checkpoint ./checkpoints/ldm_ema_best.pt --num-samples 64
```

## Training on a subset of classes

You can restrict training to some CIFAR-10 classes by name:

```bash
python train_vae.py --subset-classes airplane automobile ship truck
python train_ldm.py --subset-classes airplane automobile ship truck
```

This is useful if you want a simpler unconditional distribution first.

## Notes

- Images are normalized to [-1, 1].
- The VAE outputs a latent tensor of shape **[B, 3, 8, 8]**.
- The latent diffusion model is unconditional and denoises latent tensors of shape **[B, 3, 8, 8]**.
- Sampling uses DDPM ancestral sampling for simplicity and robustness.
- EMA is used for the diffusion model and is recommended at inference time.

## Suggested first run

For a quick proof of concept:

```bash
python train_vae.py --subset-classes automobile truck airplane ship --epochs 60
python train_ldm.py --subset-classes automobile truck airplane ship --epochs 120
python sample.py --num-samples 64
```

## Expected quality

This is a compact educational implementation, not a benchmark-tuned reproduction. The target is:

- recognizable samples
- stable training
- a clean latent diffusion pipeline

If reconstructions are too blurry, the first thing to improve is the VAE, not the diffusion model.
