import os
import torch
import pandas as pd


def load_checkpoint(
    model,
    optimizer=None,
    path=None,
    device="cpu",
    scheduler=None,
):
    if path is None and isinstance(optimizer, (str, os.PathLike)):
        path = optimizer
        optimizer = None

    if device == "cpu" and hasattr(model, "parameters"):
        try:
            device = next(model.parameters()).device
        except Exception:
            pass

    checkpoint_data = torch.load(
        path,
        map_location=device,
    )

    state_dict = checkpoint_data["model_state_dict"]
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as err:
        # Compatibility remapping for checkpoint key migrations (e.g. legacy conv.0 bottleneck naming)
        adapted_dict = {}
        for k, v in state_dict.items():
            if ".bottleneck.conv.0." in k:
                new_k = k.replace(".bottleneck.conv.0.", ".bottleneck.")
                adapted_dict[new_k] = v
            elif ".bottleneck.conv.1." in k:
                continue
            else:
                adapted_dict[k] = v

        missing, unexpected = model.load_state_dict(adapted_dict, strict=False)
        # Verify that all missing keys are non-critical newly introduced parameters (such as fusion_scale)
        critical_missing = [k for k in missing if not any(ign in k for ign in ["fusion_scale"])]
        if critical_missing:
            raise RuntimeError(
                f"Failed to load checkpoint into model due to critical missing keys: {critical_missing}"
            ) from err
        print(f"[load_checkpoint] Loaded weights with legacy compatibility adaptation (missing non-critical: {missing}).")

    if (
        optimizer is not None
        and "optimizer_state_dict" in checkpoint_data
        and checkpoint_data["optimizer_state_dict"] is not None
    ):
        optimizer.load_state_dict(
            checkpoint_data["optimizer_state_dict"]
        )

    if (
        scheduler is not None
        and checkpoint_data.get("scheduler_state_dict") is not None
    ):
        scheduler.load_state_dict(
            checkpoint_data["scheduler_state_dict"]
        )

    epoch = checkpoint_data.get("epoch", 0)
    start_epoch = epoch + 1

    best_score = checkpoint_data.get(
        "best_score",
        None,
    )

    best_epoch = checkpoint_data.get(
        "best_epoch",
        None,
    )

    extra = checkpoint_data.get(
        "extra",
        None,
    )

    print(
        f"Checkpoint loaded from: {path}\n"
        f"Resuming from epoch: {start_epoch}"
    )

    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "epoch": epoch,
        "start_epoch": start_epoch,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "extra": extra,
    }


def save_checkpoint(
    model,
    optimizer,
    epoch,
    filename,
    scheduler=None,
    best_score=None,
    best_epoch=None,
    extra=None,
):
    save_dict = {
        "epoch": epoch,
        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict() if optimizer is not None else None,
    }

    if scheduler is not None:
        save_dict[
            "scheduler_state_dict"
        ] = scheduler.state_dict()

    if best_score is not None:
        save_dict[
            "best_score"
        ] = best_score

    if best_epoch is not None:
        save_dict[
            "best_epoch"
        ] = best_epoch

    if extra is not None:
        save_dict[
            "extra"
        ] = extra

    checkpoint_directory = (
        os.path.dirname(filename)
    )

    if checkpoint_directory:
        os.makedirs(
            checkpoint_directory,
            exist_ok=True,
        )

    torch.save(
        save_dict,
        filename,
    )

    print(
        f"Checkpoint saved at epoch {epoch}: "
        f"{filename}"
    )

    # Also export standalone TorchScript model if requested or alongside checkpoint
    if extra and extra.get("export_standalone", False):
        try:
            standalone_filename = os.path.splitext(filename)[0] + "_standalone.pt"
            export_standalone_model(model, save_path=standalone_filename)
        except Exception as e:
            print(f"[save_checkpoint] Warning: Could not export standalone model: {e}")


def export_standalone_model(
    model: torch.nn.Module,
    sample_input: torch.Tensor = None,
    save_path: str = "model_standalone.pt",
    input_shape: tuple = (1, 3, 512, 512),
    device: str = None,
) -> str:
    """
    Exports a trained PyTorch model to a self-contained TorchScript file.
    The exported .pt model contains the complete computational graph and parameters,
    and can be loaded with `torch.jit.load(path)` to run inference in any Python
    environment without needing access to the model class code or repository packages.

    Args:
        model: PyTorch model module.
        sample_input: Optional sample tensor for tracing. If None, generated from input_shape.
        save_path: Output file path for the standalone .pt file.
        input_shape: Shape tuple (B, C, H, W) for dummy input if sample_input is None.
        device: Device to place dummy input on. Defaults to model's parameter device or 'cpu'.

    Returns:
        The save_path if export succeeded.
    """
    was_training = model.training
    model.eval()

    if device is None:
        try:
            device = next(model.parameters()).device
        except Exception:
            device = "cpu"

    if sample_input is None:
        sample_input = torch.randn(*input_shape, device=device)
    else:
        sample_input = sample_input.to(device)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    with torch.no_grad():
        traced_model = torch.jit.trace(
            model,
            sample_input,
            check_trace=False,
            strict=False,
        )
        torch.jit.save(traced_model, save_path)

    if was_training:
        model.train()

    print(f"[export_standalone_model] Successfully saved self-contained model to: {save_path}")
    return save_path



def save_train_history(
    history_path,
    epochs,
    train_losses,
    train_dice_scores,
    train_iou_scores,
    epoch_run_times,
    **kwargs,
):

    history_directory = (
        os.path.dirname(
            history_path
        )
    )

    if history_directory:

        os.makedirs(
            history_directory,
            exist_ok=True,
        )

    data = {
        "epoch":
            epochs,

        "train_loss":
            train_losses,

        "train_dice":
            train_dice_scores,

        "train_iou":
            train_iou_scores,

        "epoch_run_time":
            epoch_run_times,
    }
    data.update({k: v for k, v in kwargs.items() if v is not None})

    history_df = pd.DataFrame(data)

    history_df.to_csv(
        history_path,
        index=False,
    )