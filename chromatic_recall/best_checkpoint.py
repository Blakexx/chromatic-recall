"""Best-checkpoint hook, lifted out of the fork's `zoology/train.py` so the trainer stays upstream.

Keeps the single best-by-validation-accuracy model `state_dict` at the path in the environment variable
`BEST_CKPT_PATH`, enabling post-hoc re-evaluation (rank, slices) without retraining. Inactive when the variable
is unset. Call `save_best(trainer, metrics, epoch_idx)` once per eval, right after `trainer.test(epoch_idx)`
(for instance from a `Trainer` subclass that overrides `test`), with `trainer.model` the model and `metrics` the
dict `test` returned.
"""
import os

import torch


def save_best(trainer, metrics: dict, epoch_idx: int, metric: str = "valid/accuracy") -> bool:
    """Save `trainer.model` if `metrics[metric]` beats the best so far. Returns True if a checkpoint was written."""
    ckpt_path = os.environ.get("BEST_CKPT_PATH")
    if not ckpt_path:
        return False
    acc = float(metrics.get(metric, 0.0))
    if acc <= getattr(trainer, "_best_ckpt_acc", -1.0):
        return False
    trainer._best_ckpt_acc = acc
    try:
        os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
        torch.save({"model": trainer.model.state_dict(), "epoch": epoch_idx, "valid_accuracy": acc}, ckpt_path)
    except Exception as e:  # a failed save never stops a run
        print(f"[ckpt] save failed: {e}", flush=True)
        return False
    return True
