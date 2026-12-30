"""
ContinualTrainer: a subclass of the ORIGINAL Trainer (trainer/trainer.py stays untouched).

It reuses everything from Trainer (train loop, validate, callbacks, on_epoch_* dispatch) and only
  * runs the hooks of the CL methods inside the epoch loop           (train_epoch)
  * keeps the raw clips of the episode for methods that need them    (process_batch)
  * wraps train() with before_task / after_task + CL-state hand-over
  * makes load_checkpoint() start a new task cleanly                  (fresh Adam + epoch 0 by default;
                                                                       also accepts DDP / non-DDP checkpoints)
The call signature of the original methods is unchanged, so main.py's existing
`trainer.load_checkpoint(LOAD_CHECKPOINT, validation=False)` and `trainer.train(...)` keep working as they are.
"""
import os

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from .trainer import Trainer
from .cl_methods import BatchContext
from .cl_utils import unwrap, strip_module_prefix, set_bn_eval


class ContinualTrainer(Trainer):
    def __init__(
        self,
        *args,
        methods=None,                    # list of CLMethod objects (trainer/cl_methods.py)
        freeze_bn=False,                 # keep BatchNorm running statistics fixed while training
        reset_optimizer_on_load=True,    # load_checkpoint(): weights only, fresh Adam, epoch 0 (new task)
        cl_state_in=None,                # cl_state.pt of the previous stage (3+ task sequences)
        cl_state_out=None,               # where to write this stage's cl_state.pt (rank 0, after training)
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.methods = list(methods) if methods else []
        names = [m.name for m in self.methods]
        assert len(names) == len(set(names)), f"CL method names must be unique, got {names}"
        self.freeze_bn = freeze_bn
        self.reset_optimizer_on_load = reset_optimizer_on_load
        self.cl_state_in, self.cl_state_out = cl_state_in, cl_state_out
        self.last_inputs = None
        self.cl_logs = {}                # method name -> [mean extra loss per epoch]

    # ------------------------------------------------------------------ #
    def process_batch(self, batch):
        """Same as Trainer.process_batch, plus it keeps the (already on-device) clips for CL methods."""
        support_samples, support_labels, query_samples, query_labels = batch
        support_samples = support_samples.to(self.device)
        support_labels = support_labels.to(self.device)
        query_samples = query_samples.to(self.device)
        query_labels = query_labels.to(self.device)
        x = torch.cat([support_samples, query_samples], dim=0)
        self.last_inputs = x
        n_support = support_samples.shape[0]
        del support_samples, query_samples
        preds = self.model(x)
        return preds[:n_support], support_labels, preds[n_support:], query_labels

    def _cl_loss(self, ctx):
        total, parts = 0.0, {}
        for method in self.methods:
            term = method.loss(self, ctx)
            if term is not None:
                total = total + term
                parts[method.name] = term.detach()
        return total, parts

    def train_epoch(self, epoch_idx=None, verbose=False):
        self.model.train()
        if self.freeze_bn:
            set_bn_eval(self.model)
        epoch_losses, epoch_accuracies = [], []
        epoch_parts = {m.name: [] for m in self.methods}
        train_loader = tqdm(self.train_loader) if verbose else self.train_loader
        for batch in train_loader:
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                support_preds, support_labels, query_preds, query_labels = self.process_batch(batch)
                loss, acc = self.loss_fn(support_preds, support_labels, query_preds, query_labels)
                ctx = BatchContext(batch, self.last_inputs, support_preds, support_labels, query_preds, query_labels)
                extra, parts = self._cl_loss(ctx)
                total_loss = loss + extra
            total_loss.backward()
            for method in self.methods:
                method.after_backward(self)
            self.optimizer.step()
            for method in self.methods:
                method.after_step(self)
            self.last_inputs = None

            epoch_losses.append(loss.item())            # prototypical loss only -> callbacks' monitor="loss" is unchanged
            epoch_accuracies.append(acc)
            for name, v in parts.items():
                epoch_parts[name].append(v.item())
            if verbose:
                extra_txt = "".join(f", {n}: {v[-1]:.4f}" for n, v in epoch_parts.items() if v)
                train_loader.set_description(f"Epoch [{epoch_idx}]: Loss: {loss:.4f}, Acc: {acc:.4f}{extra_txt}")
        for name, values in epoch_parts.items():
            self.cl_logs.setdefault(name, []).append(float(np.mean(values)) if values else 0.0)
        if verbose and self.cl_logs:
            print("  CL terms (epoch mean): " + ", ".join(f"{n}={v[-1]:.4f}" for n, v in self.cl_logs.items()))
        return np.mean(epoch_losses), np.mean(epoch_accuracies)

    # ------------------------------------------------------------------ #
    def load_checkpoint(self, checkpoint_path, validation=False):
        """Same signature as Trainer.load_checkpoint. Accepts checkpoints with or without 'module.' prefixes.
        With reset_optimizer_on_load=True (default) the optimizer state and epoch counter are NOT restored:
        a new task starts with a fresh Adam and epoch 0. Set it to False to get the original behaviour."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        unwrap(self.model).load_state_dict(strip_module_prefix(checkpoint["model_state_dict"]))
        if not validation and not self.reset_optimizer_on_load:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "epoch" in checkpoint:
                self.epoch = checkpoint["epoch"]

    def train(self, n_epochs, verbose=False):
        if self.cl_state_in:
            self.load_cl_state(self.cl_state_in)
        for method in self.methods:
            method.before_task(self)
        super().train(n_epochs, verbose)
        for method in self.methods:
            method.after_task(self)
        is_main = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        if self.cl_state_out and self.methods and is_main:
            self.save_cl_state(self.cl_state_out)

    def on_epoch_end(self, **kwargs):
        super().on_epoch_end(**kwargs)                  # original callbacks first
        for method in self.methods:
            method.after_epoch(self, kwargs)

    # ------------------------------------------------------------------ #
    def save_cl_state(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({m.name: m.state_dict() for m in self.methods}, path)

    def load_cl_state(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        for m in self.methods:
            if m.name in state:
                m.load_state_dict(state[m.name])
