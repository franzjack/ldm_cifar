from __future__ import annotations

import copy
import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        ema_state = self.ema_model.state_dict()
        model_state = model.state_dict()
        for k, v in ema_state.items():
            if not torch.is_floating_point(v):
                v.copy_(model_state[k])
            else:
                v.mul_(self.decay).add_(model_state[k], alpha=1.0 - self.decay)
