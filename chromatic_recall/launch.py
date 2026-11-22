"""Our runs' additions to upstream zoology, as code around it (a Trainer subclass and a train wrapper), never edits of it.

  * the best-by-validation checkpoint (`best_checkpoint.save_best`, on `BEST_CKPT_PATH`) after every eval;
  * a `MODEL_STATS_JSON {...}` stdout line (parameters, state size) and a `FLOPS_JSON {...}` line (forward FLOPs at the
    training batch, from torch's profiler) after the model is built, for a runner that scrapes a run's stdout.

    python -m chromatic_recall.launch CONFIG.py [options]     zoology.launch's command line, with `train` replaced
"""
from __future__ import annotations

import json

import torch
from zoology import launch as _zoology_launch
from zoology.config import TrainConfig
from zoology.data.utils import prepare_continuous_data, prepare_data
from zoology.logger import WandbLogger
from zoology.model import ContinuousInputModel, LanguageModel
from zoology.train import Trainer
from zoology.utils import set_determinism

from chromatic_recall.best_checkpoint import save_best


class RecallTrainer(Trainer):
    """Upstream's trainer, saving the best-by-validation checkpoint after each eval (inactive without BEST_CKPT_PATH)."""

    def test(self, epoch_idx: int):
        metrics = super().test(epoch_idx)
        save_best(self, metrics, epoch_idx)
        return metrics


def model_stats(model, config: TrainConfig) -> dict:
    """The trainable parameter count and the state size at the longest test sequence."""
    max_seq_len = max(c.input_seq_len for c in config.data.test_configs)
    return {"num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "state_size": model.state_size(sequence_length=max_seq_len)}


def forward_flops(model, config: TrainConfig) -> dict:
    """Forward FLOPs of one training batch at the longest training sequence, by op, from torch's profiler."""
    from torch.profiler import ProfilerActivity, profile

    batch = config.data.batch_size if isinstance(config.data.batch_size, int) else config.data.batch_size[0]
    seq = max(c.input_seq_len for c in config.data.train_configs)
    device = next(model.parameters()).device
    x = torch.randint(0, config.data.train_configs[0].vocab_size, (batch, seq), device=device)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    was_training = model.training
    model.eval()
    with torch.no_grad(), profile(activities=activities, with_flops=True) as prof:
        model(x)
    model.train(was_training)
    by_op: dict = {}
    for event in prof.key_averages():
        flops = getattr(event, "flops", 0) or 0
        if flops > 0:
            by_op[event.key] = by_op.get(event.key, 0) + flops
    return {"forward_flops": sum(by_op.values()), "flops_by_op": by_op, "batch": batch, "seq_len": seq}


def train(config: TrainConfig):
    """`zoology.train.train`, with `RecallTrainer` and the two stdout lines."""
    set_determinism(config.seed)
    logger = WandbLogger(config)
    logger.log_config(config)
    config.print()

    if config.input_type == "continuous":
        model = ContinuousInputModel(config.model)
        train_dataloader, test_dataloader = prepare_continuous_data(
            config.data, embeddings=model.backbone.embeddings.word_embeddings.weight.detach())
    else:
        model = LanguageModel(config.model)
        train_dataloader, test_dataloader = prepare_data(config.data)

    logger.log_model(model, config=config)
    print(f"MODEL_STATS_JSON {json.dumps(model_stats(model, config))}", flush=True)
    try:
        print(f"FLOPS_JSON {json.dumps(forward_flops(model, config))}", flush=True)
    except Exception as e:  # a profiler failure is reported, never fatal
        print(f"FLOPS_JSON {json.dumps({'forward_flops': None, 'error': f'{type(e).__name__}: {str(e)[:200]}'})}", flush=True)

    RecallTrainer(
        model=model,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        input_type=config.input_type,
        max_epochs=config.max_epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        early_stopping_metric=config.early_stopping_metric,
        early_stopping_threshold=config.early_stopping_threshold,
        slice_keys=config.slice_keys,
        loss_type=config.loss_type,
        device="cuda" if torch.cuda.is_available() else "cpu",
        logger=logger,
    ).fit()
    logger.finish()


def main():
    _zoology_launch.train = train  # zoology.launch's runner calls its module-level `train`
    _zoology_launch.main()


if __name__ == "__main__":
    main()
