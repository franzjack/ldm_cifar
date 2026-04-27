from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .utils import CIFAR10_CLASSES


class CIFAR10WithOptionalSubset(torch.utils.data.Dataset):
    def __init__(self, root: str, train: bool, subset_classes: Optional[Sequence[str]] = None) -> None:
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        print(f"Loading CIFAR-10 dataset from {root} (train={train})...")
        self.dataset = datasets.CIFAR10(root=root, train=train, download=False, transform=self.transform)

        if subset_classes is not None and len(subset_classes) > 0:
            class_to_idx = {name: i for i, name in enumerate(CIFAR10_CLASSES)}
            missing = [name for name in subset_classes if name not in class_to_idx]
            if missing:
                raise ValueError(f"Unknown CIFAR-10 class names: {missing}. Valid names: {CIFAR10_CLASSES}")
            allowed = {class_to_idx[name] for name in subset_classes}
            indices = [i for i, target in enumerate(self.dataset.targets) if target in allowed]
            self.dataset = Subset(self.dataset, indices)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        return self.dataset[index]


def make_dataloaders(
    data_root: str,
    batch_size: int,
    num_workers: int = 4,
    subset_classes: Optional[Sequence[str]] = None,
) -> tuple[DataLoader, DataLoader]:
    train_ds = CIFAR10WithOptionalSubset(data_root, train=True, subset_classes=subset_classes)
    test_ds = CIFAR10WithOptionalSubset(data_root, train=False, subset_classes=subset_classes)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, test_loader
