from __future__ import annotations

import os
import math
import random
from typing import Iterable, Optional

import numpy as np
import torch
from torchvision.utils import make_grid, save_image


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@torch.no_grad()
def save_image_grid(x: torch.Tensor, path: str, nrow: int = 8, value_range: tuple[float, float] = (-1.0, 1.0)) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = x.detach().cpu().clamp(*value_range)
    x = (x - value_range[0]) / (value_range[1] - value_range[0])
    grid = make_grid(x, nrow=nrow)
    save_image(grid, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.count)


def count_parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
