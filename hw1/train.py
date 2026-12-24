"""
Training loop for the bag-of-words multi-label classifier.

Uses BCEWithLogitsLoss, monitors validation weighted F1, and stops early when
validation performance stops improving.

Training outline for each epoch:
    1. Forward a mini-batch, compute BCEWithLogitsLoss, back-propagate, step.
    2. Measure train/val loss and weighted F1 without updating weights.
    3. If validation F1 improved, save a checkpoint of the current weights.
    4. If validation F1 has not improved for `patience` epochs, stop early.

After the loop, the model is restored to the best checkpoint so callers always
receive the weights that scored highest on the validation set.
"""

from copy import deepcopy
from typing import Any

import torch
from torch import nn
from eval import evaluate_metrics


def _mean_loss(model, data_loader, loss_fn, device):
    """Average loss over a data loader without updating weights.

    Used to log validation (and, if desired, train) loss after each epoch.
    The model is switched to eval mode so Dropout is off and LayerNorm uses
    the current batch statistics in the same way as at test time.
    """
    model.eval()
    total_loss = 0.0
    total_examples = 0
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            # loss_fn returns the mean over the current mini-batch. Multiply by
            # batch size so the final average is weighted by the number of
            # examples, including a possibly smaller last batch.
            loss = loss_fn(logits, targets)
            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size
    return total_loss / max(total_examples, 1)


def _build_optimizer(model, optimizer_name, learning_rate, weight_decay):
    """Create the requested optimizer over all trainable model parameters.

    weight_decay is L2 regularization: it penalizes large weights and is one
    of the tools used to reduce overfitting on this small dataset.
    """
    name = optimizer_name.lower()
    if name == "adam":
        # Adam is the default: adaptive per-parameter learning rates work well
        # with sparse bag-of-words features.
        return torch.optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    if name == "adamw":
        # AdamW decouples weight decay from the adaptive gradient update.
        return torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    if name == "sgd":
        # SGD with momentum is included so main.py can compare optimizers.
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def train_model(
    model,
    predict_fn,
    train_loader,
    val_loader,
    device,
    save_path="best_model.pt",
    learning_rate=1e-3,
    num_epochs=80,
    patience=8,
    weight_decay=1e-4,
    optimizer_name="adam",
    verbose=True,
):
    """
    Train `model` and keep the checkpoint with the best validation weighted F1.

    Args:
        model: A BoWClassifier (or compatible nn.Module) that returns logits.
        predict_fn: Converts logits to 0/1 predictions; usually model.predict.
        train_loader: Shuffled DataLoader of (bag-of-words, multi-hot labels).
        val_loader: Unshuffled DataLoader used only for monitoring.
        device: torch.device("cuda") or torch.device("cpu").
        save_path: File where the best state_dict is written.
        learning_rate: Optimizer step size.
        num_epochs: Maximum number of full passes over the training set.
        patience: Stop if validation F1 does not improve for this many epochs.
        weight_decay: L2 penalty passed to the optimizer.
        optimizer_name: One of "adam", "adamw", or "sgd".
        verbose: If True, print per-epoch metrics.

    Returns the model loaded with the best weights. Training history is stored
    on `model.history` for plotting and experiment logs.
    """
    model = model.to(device)
    # BCEWithLogitsLoss is the standard multi-label loss: it applies a sigmoid
    # to each logit and then binary cross-entropy against the 0/1 target.
    # Combining sigmoid and BCE in one function is numerically more stable
    # than applying them separately.
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = _build_optimizer(model, optimizer_name, learning_rate, weight_decay)

    # Per-epoch curves used by experiments.py and the written report.
    history: dict[str, list[Any]] = {
        "train_loss": [],
        "val_loss": [],
        "train_f1": [],
        "val_f1": [],
    }

    # Track the best validation score and a CPU copy of the matching weights.
    # deepcopy is required because state_dict tensors would otherwise keep
    # changing as training continues.
    best_val_f1 = -1.0
    best_state = deepcopy(model.state_dict())
    epochs_without_improve = 0

    for epoch in range(1, num_epochs + 1):
        # train() turns Dropout on so the network cannot rely on every unit.
        model.train()
        running_loss = 0.0
        seen = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            # Clear leftover gradients from the previous mini-batch.
            optimizer.zero_grad()
            logits = model(inputs)
            loss = loss_fn(logits, targets)
            # Back-propagation fills .grad on every parameter.
            loss.backward()
            # The optimizer uses those gradients to update the weights.
            optimizer.step()

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            seen += batch_size

        # Epoch-level metrics. evaluate_metrics puts the model in eval mode.
        train_loss = running_loss / max(seen, 1)
        val_loss = _mean_loss(model, val_loader, loss_fn, device)
        train_f1, *_ = evaluate_metrics(model, train_loader, predict_fn, device)
        val_f1, *_ = evaluate_metrics(model, val_loader, predict_fn, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_f1"].append(float(train_f1))
        history["val_f1"].append(float(val_f1))

        if verbose:
            print(
                f"Epoch {epoch:03d} | "
                f"train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
                f"train F1 {train_f1:.4f} | val F1 {val_f1:.4f}"
            )

        # Keep the checkpoint with the highest validation weighted F1.
        # A small 1e-4 margin ignores tiny fluctuations that are not real gains.
        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = float(val_f1)
            best_state = deepcopy(model.state_dict())
            torch.save(best_state, save_path)
            epochs_without_improve = 0
        else:
            # No meaningful improvement: count toward early stopping.
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                if verbose:
                    print(
                        f"Early stopping at epoch {epoch}: "
                        f"validation F1 did not improve for {patience} epochs."
                    )
                break

    # Restore the best checkpoint even if later epochs overfit.
    model.load_state_dict(best_state)
    model.history = history

    f1_weighted, precision, recall, f1, support = evaluate_metrics(
        model, val_loader, predict_fn, device
    )
    if verbose:
        print(f"*** Best (weighted) F1: {f1_weighted} ***")
        print(f"*** Best model weights saved at {save_path} ***")

    return model
