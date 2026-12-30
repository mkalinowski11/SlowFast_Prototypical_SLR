
import copy
import os

import torch
import torch.nn as nn
import torch.distributed as dist


# --------------------------------------------------------------------------- #
# Model / checkpoint utilities
# --------------------------------------------------------------------------- #
def unwrap(model):
    """Return the underlying module of a DDP / DataParallel wrapper."""
    return model.module if hasattr(model, "module") else model


def strip_module_prefix(state_dict):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}


def _bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def set_bn_eval(model):
    """BatchNorm layers -> eval mode (running stats frozen, affine params still train).
    Call right after model.train(). Affine params are deliberately NOT frozen: switching requires_grad
    off after the DDP wrap would leave DDP waiting for their gradients."""
    for m in _bn_layers(unwrap(model)):
        m.eval()


def snapshot_teacher(model):
    """Frozen eval-mode copy of the current model (e.g. the previous-task model)."""
    teacher = copy.deepcopy(unwrap(model))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def _dist_on():
    return dist.is_available() and dist.is_initialized()


# --------------------------------------------------------------------------- #
# Importance estimation (EWC Fisher / MAS)
# --------------------------------------------------------------------------- #
def estimate_importance(model, loader, device, kind, loss_fn=None, n_episodes=200, normalize="mean"):
    """
    kind = "ewc": mean over episodes of (d proto_loss / d theta)^2
                  (batch-gradient Fisher approximation: one gradient per *episode*, not per clip;
                   its overall scale is arbitrary, hence the normalisation and the lambda sweep)
    kind = "mas": mean over episodes of |d (mean ||f(x)||^2) / d theta|  (label-free; batch-level MAS)
    `loader` must yield the same (support, s_labels, query, q_labels) batches as training.
    Averaged across DDP ranks. The model is put in eval() (BN running stats untouched) and restored.
    """
    assert kind in ("ewc", "mas")
    m = unwrap(model)
    was_training = m.training
    m.eval()
    imp = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in m.named_parameters() if p.requires_grad}
    done = 0
    for batch in loader:
        if done >= n_episodes:
            break
        s, sl, q, ql = batch
        s, sl, q, ql = s.to(device), sl.to(device), q.to(device), ql.to(device)
        m.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            preds = m(torch.cat([s, q], dim=0))
            if kind == "ewc":
                loss, _ = loss_fn(preds[: s.shape[0]], sl, preds[s.shape[0]:], ql)
            else:
                loss = preds.float().pow(2).sum(dim=1).mean()
        loss.backward()
        for n, p in m.named_parameters():
            if p.grad is not None and n in imp:
                g = p.grad.detach().float()
                imp[n] += g.pow(2) if kind == "ewc" else g.abs()
        done += 1
    m.zero_grad(set_to_none=True)
    m.train(was_training)

    imp = {n: v / max(done, 1) for n, v in imp.items()}
    if _dist_on():
        for v in imp.values():
            dist.all_reduce(v, op=dist.ReduceOp.SUM)
            v /= dist.get_world_size()
    if normalize == "mean":  # global mean importance = 1 -> lambda comparable across runs
        total = sum(v.sum() for v in imp.values())
        count = sum(v.numel() for v in imp.values())
        scale = (total / count).clamp_min(1e-12)
        imp = {n: v / scale for n, v in imp.items()}
    return imp


def get_or_compute_importance(model, make_loader, device, kind, loss_fn, n_episodes, cache_path, normalize="mean"):
    """
    Compute once, cache to disk. Rank 0 decides whether the cache exists and broadcasts the decision,
    so all ranks take the same branch (avoids all_reduce deadlocks).
    """
    exists = [os.path.exists(cache_path)]
    if _dist_on():
        dist.broadcast_object_list(exists, src=0)
    if exists[0]:
        return {n: v.to(device) for n, v in torch.load(cache_path, map_location=device).items()}
    imp = estimate_importance(model, make_loader(), device, kind, loss_fn, n_episodes, normalize)
    if not _dist_on() or dist.get_rank() == 0:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        torch.save({n: v.cpu() for n, v in imp.items()}, cache_path)
    if _dist_on():
        dist.barrier()
    return imp


# --------------------------------------------------------------------------- #
# Weight-space methods (post-hoc; operate on state dicts) — used by merge_checkpoints.py
# --------------------------------------------------------------------------- #
def interpolate_state_dicts(sd_old, sd_new, lam):
    """theta = (1 - lam) * theta_old + lam * theta_new (lam=1 -> pure new model). Non-float buffers from new."""
    sd_old, sd_new = strip_module_prefix(sd_old), strip_module_prefix(sd_new)
    out = {}
    for k, v_new in sd_new.items():
        if v_new.is_floating_point():
            out[k] = ((1 - lam) * sd_old[k].float() + lam * v_new.float()).to(v_new.dtype)
        else:
            out[k] = v_new.clone()
    return out


def magmax_merge(sd_init, sd_sequence, lam=1.0):
    """
    MagMax-style merge (Marczak et al., ECCV 2024): task vectors are the differences between consecutive
    *sequentially fine-tuned* checkpoints; per parameter keep the task vector with the largest magnitude.
      sd_init      : checkpoint before the sequence (e.g. C0, LSA64-trained)
      sd_sequence  : [after task 2, after task 3, ...], each fine-tuned starting from the previous one
    With a single new task this reduces to interpolation with coefficient lam.
    NOTE: written from the paper's description - compare with the authors' code before publishing numbers.
    """
    sd_init = strip_module_prefix(sd_init)
    seq = [strip_module_prefix(sd) for sd in sd_sequence]
    out, prev, taus = {}, sd_init, []
    for sd in seq:
        taus.append({k: sd[k].float() - prev[k].float() for k in sd_init if sd_init[k].is_floating_point()})
        prev = sd
    for k, v in sd_init.items():
        if v.is_floating_point():
            stack = torch.stack([t[k] for t in taus], dim=0)
            idx = stack.abs().argmax(dim=0, keepdim=True)
            out[k] = (v.float() + lam * stack.gather(0, idx).squeeze(0)).to(v.dtype)
        else:
            out[k] = seq[-1][k].clone()
    return out


@torch.no_grad()
def recalibrate_bn(model, loader, device, n_episodes=50):
    """Re-estimate BN running statistics (cumulative average) on data from ALL tasks; use after merging."""
    m = unwrap(model)
    bns = _bn_layers(m)
    old_momentum = [b.momentum for b in bns]
    for b in bns:
        b.reset_running_stats()
        b.momentum = None
    m.train()
    for i, (s, _, q, _) in enumerate(loader):
        if i >= n_episodes:
            break
        x = torch.cat([s, q], dim=0).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            m(x)
    for b, mom in zip(bns, old_momentum):
        b.momentum = mom
    m.eval()
