import hashlib
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .cl_utils import unwrap, snapshot_teacher, get_or_compute_importance


@dataclass
class BatchContext:
    batch: Any                      # raw (support, s_labels, query, q_labels) from the loader (CPU)
    inputs: torch.Tensor            # cat([support, query]) already on the training device
    support_preds: torch.Tensor
    support_labels: torch.Tensor
    query_preds: torch.Tensor
    query_labels: torch.Tensor

    @property
    def embeddings(self):
        return torch.cat([self.support_preds, self.query_preds], dim=0)


class CLMethod:
    name = "cl_method"

    def before_task(self, trainer): pass
    def loss(self, trainer, ctx): return None
    def after_backward(self, trainer): pass
    def after_step(self, trainer): pass
    def after_epoch(self, trainer, logs): pass
    def after_task(self, trainer): pass
    def state_dict(self): return {}
    def load_state_dict(self, state): pass


# --------------------------------------------------------------------------- #
# Embedding distillation  (LwF-style on current clips, DER-style on replayed clips)
# --------------------------------------------------------------------------- #
class EmbeddingDistillation(CLMethod):
  
    name = "distill"

    def __init__(self, weight=1.0):
        self.weight = weight
        self.teacher = None

    def before_task(self, trainer):
        self.teacher = snapshot_teacher(trainer.model)     # previous-task weights are loaded at this point

    def loss(self, trainer, ctx):
        with torch.no_grad():
            target = self.teacher(ctx.inputs)
        return self.weight * F.mse_loss(ctx.embeddings.float(), target.float())

    def after_task(self, trainer):
        self.teacher = None                                # free GPU memory


# --------------------------------------------------------------------------- #
# EWC / MAS:  lam * sum_i Omega_i * (theta_i - theta*_i)^2
# --------------------------------------------------------------------------- #
class ParamImportancePenalty(CLMethod):
  
    kind = None

    def __init__(self, lam, make_loader, cache_key, n_episodes=200, cache_dir="./checkpoints/importance",
                 gamma=1.0, normalize="mean"):
        assert self.kind in ("ewc", "mas") and cache_key
        self.name = self.kind
        self.lam, self.make_loader, self.n_episodes = lam, make_loader, n_episodes
        self.cache_dir, self.gamma, self.normalize = cache_dir, gamma, normalize
        self.cache_key = cache_key
        self.importance = None       # accumulated over tasks
        self.anchor = None           # weights at the start of this task

    def before_task(self, trainer):
        tag = hashlib.md5(f"{self.cache_key}|{self.kind}|{self.n_episodes}|{self.normalize}".encode()).hexdigest()[:8]
        path = os.path.join(self.cache_dir, f"importance_{self.kind}_{tag}.pt")
        new = get_or_compute_importance(trainer.model, self.make_loader, trainer.device, self.kind,
                                        trainer.loss_fn, self.n_episodes, path, self.normalize)
        self._consolidate(trainer.model, new)

    @torch.no_grad()
    def _consolidate(self, model, new_importance):
        params = dict(unwrap(model).named_parameters())
        imp = {}
        for n, p in params.items():
            if n not in new_importance:
                continue
            new = new_importance[n].to(p.device)
            if self.importance is not None and n in self.importance:
                imp[n] = self.gamma * self.importance[n].to(p.device) + new
            else:
                imp[n] = new.clone()
        self.importance = imp
        self.anchor = {n: params[n].detach().clone() for n in imp}

    def loss(self, trainer, ctx):
        total = 0.0
        for n, p in unwrap(trainer.model).named_parameters():
            if n in self.importance:
                total = total + (self.importance[n] * (p - self.anchor[n]).pow(2)).sum()
        return self.lam * total

    def state_dict(self):
        return {"importance": {n: v.cpu() for n, v in (self.importance or {}).items()}}

    def load_state_dict(self, state):
        self.importance = dict(state["importance"]) if state.get("importance") else None


class EWC(ParamImportancePenalty):
    kind = "ewc"


class MAS(ParamImportancePenalty):
    kind = "mas"
