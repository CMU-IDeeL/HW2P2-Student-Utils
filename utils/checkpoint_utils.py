"""Save and load HW2P2 checkpoints.

Preserves model weights, training state, validation metrics, and the associated
W&B run so you can resume training or load a saved model for inference.
"""

from pathlib import Path

import torch

__all__ = ["save_model", "load_model"]


def _weight_model(model):
    while isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        model = model.module
    return model


def save_model(model, optimizer, scheduler, metrics, epoch, path, *, scaler, best_metrics):
    target = _weight_model(model)
    if getattr(target, "_submission_load_failed", False):
        raise RuntimeError("Cannot save weights after a failed checkpoint load.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": target.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict(),
        "metrics": {key: float(value) for key, value in metrics.items()},
        "epoch": int(epoch),
        "best_metrics": {
            "best_cls_acc": float(best_metrics["best_cls_acc"]),
            "best_eer": float(best_metrics["best_eer"]),
            "best_combined_score": float(best_metrics["best_combined_score"]),
        },
        "submission_tracking": {
            "version": 1,
            "wandb_ref": getattr(target, "_submission_wandb_ref", None),
        },
    }, path)
    print(f"Checkpoint saved at {path}")


def load_model(model, optimizer=None, scheduler=None, path="./checkpoint.pth", device=None, *, resume_training=False, scaler=None):
    target = _weight_model(model)
    target._submission_wandb_ref = None
    target._submission_load_failed = True
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["model_state_dict"]
        if state and all(key.startswith("module.") for key in state):
            state = {key[7:]: value for key, value in state.items()}
        target.load_state_dict(state, strict=True)
        if resume_training:
            if optimizer is None or checkpoint.get("optimizer_state_dict") is None:
                raise ValueError("This checkpoint does not contain the optimizer state required to resume.")
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            saved_scheduler = checkpoint.get("scheduler_state_dict")
            if (scheduler is None) != (saved_scheduler is None):
                raise ValueError("Use the same scheduler configuration when resuming training.")
            if scheduler is not None:
                scheduler.load_state_dict(saved_scheduler)
            if checkpoint.get("scaler_state_dict") is not None:
                if scaler is None:
                    raise ValueError("Pass the training AMP scaler when resuming this checkpoint.")
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            else:
                print("Note: this older checkpoint has no AMP scaler state; using a fresh scaler.")
        ref = checkpoint.get("submission_tracking", {}).get("wandb_ref")
        if ref is None:
            old_path = checkpoint.get("wandb_run_path")
            if isinstance(old_path, str) and len(old_path.split("/")) == 3:
                entity, project, run_id = old_path.split("/")
                ref = {"entity": entity, "project": project, "run_id": run_id, "run_name": run_id}
        metrics = dict(checkpoint.get("metrics", {}))
        metrics["_best_metrics"] = checkpoint.get("best_metrics", {})
        epoch = int(checkpoint.get("epoch", -1))
        target._submission_wandb_ref = ref
        target._submission_load_failed = False
    except Exception as exc:
        raise RuntimeError(
            "Checkpoint loading failed. Do not run inference or training until "
            "a compatible checkpoint has loaded successfully."
        ) from exc
    if ref is None:
        print("Note: this checkpoint has no W&B association. Set KAGGLE_WANDB_RUN_OVERRIDE before inference.")
    print(f"Checkpoint loaded from {path} (completed epoch {epoch + 1})")
    return model, optimizer, scheduler, epoch, metrics
