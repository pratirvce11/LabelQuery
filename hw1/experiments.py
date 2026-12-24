"""
Hyper-parameter search for the HW1 bag-of-words classifier.

Varies learning rate, dropout, and hidden-layer width/depth (27 combinations).
Writes a results table and loss-curve plots used in the report.

The three axes of the grid are:
    - learning rate: 1e-2, 1e-3, 3e-4
    - dropout: 0.0, 0.3, 0.5
    - architecture: small (256,), medium (512, 256), deep (512, 256, 128)

That is 3 x 3 x 3 = 27 runs, which satisfies the assignment requirement of
varying at least three things with at least nine combinations.

Each run:
    1. Resets the random seed so weight initialization is comparable.
    2. Rebuilds a shuffled training DataLoader with the same seed.
    3. Trains a fresh BoWClassifier with early stopping on validation F1.
    4. Scores train / val / test weighted F1.
    5. Saves a loss-curve plot and the per-epoch history JSON.

Outputs (under --out_dir, default experiments/):
    results.csv / results.json   ranked by validation weighted F1
    plots/<run_name>.png         train vs validation loss
    <run_name>_history.json      per-epoch losses and F1 scores
    checkpoints/<run_name>.pt    best weights for that run
"""

import argparse
import csv
import itertools
import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from eval import evaluate_metrics
from model import BoWClassifier, predict
from preprocess import get_data
from train import train_model


# Grid axes. Changing these tuples changes the number of experiments.
LEARNING_RATES = (1e-2, 1e-3, 3e-4)
DROPOUTS = (0.0, 0.3, 0.5)
ARCHITECTURES = {
    "small": (256,),
    "medium": (512, 256),
    "deep": (512, 256, 128),
}


def set_seed(seed: int) -> None:
    """Reset RNGs so each hyper-parameter setting starts from a comparable state."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(csv_path, vectorizer, label_to_id, batch_size, shuffle):
    """Turn one CSV split into a DataLoader of bag-of-words tensors.

    shuffle=True is used only for the training split. Validation and test
    loaders keep a fixed order because metrics do not depend on batch order.
    """
    features, targets = get_data(
        csv_path, vectorizer, include_y=True, label_to_id=label_to_id
    )
    dataset = TensorDataset(features, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def plot_loss_curves(history, title, out_path):
    """Save a train-vs-validation BCEWithLogits loss plot for one run.

    The assignment asks for loss curves for at least three settings. This
    helper writes one PNG per grid point so any subset can be used later.
    """
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(6.5, 4.0))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("BCEWithLogits loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=243)
    parser.add_argument("--out_dir", default="experiments")
    args = parser.parse_args()

    # Create output folders up front so later writes never fail on a missing dir.
    out_dir = Path(args.out_dir)
    plot_dir = out_dir / "plots"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Labels and the fitted vectorizer are shared by every run.
    with open("./data/all_labels.csv") as f_labels:
        labels = [line.strip() for line in f_labels if line.strip()]
    label_to_id = {label: i for i, label in enumerate(labels)}
    vectorizer = joblib.load("./vectorizer.joblib")

    # Validation and test loaders do not need to be rebuilt per run because
    # they are never shuffled.
    val_loader = load_split(
        "./data/val.csv", vectorizer, label_to_id, args.batch_size, shuffle=False
    )
    test_loader = load_split(
        "./data/test.csv", vectorizer, label_to_id, args.batch_size, shuffle=False
    )

    input_size = len(vectorizer.vocabulary_)
    num_labels = len(label_to_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running experiments on {device}")

    results = []
    # Cartesian product of the three hyper-parameter axes.
    combos = list(
        itertools.product(LEARNING_RATES, DROPOUTS, ARCHITECTURES.items())
    )

    for run_idx, (lr, dropout, (arch_name, hidden_dims)) in enumerate(combos, start=1):
        # Reset the seed before every run so differences come from the
        # hyper-parameters rather than from a different random initialization.
        set_seed(args.seed)
        run_name = f"lr{lr:g}_drop{dropout:g}_{arch_name}"
        print(f"\n===== Run {run_idx}/{len(combos)}: {run_name} =====")

        # Recreate the shuffled train loader so each run sees the same batch order.
        train_loader = load_split(
            "./data/train.csv", vectorizer, label_to_id, args.batch_size, shuffle=True
        )

        model = BoWClassifier(
            input_size=input_size,
            num_labels=num_labels,
            hidden_dims=hidden_dims,
            dropout=dropout,
            use_layer_norm=True,
        )
        save_path = ckpt_dir / f"{run_name}.pt"
        model = train_model(
            model,
            predict,
            train_loader,
            val_loader,
            device,
            save_path=str(save_path),
            learning_rate=lr,
            num_epochs=args.epochs,
            patience=args.patience,
            weight_decay=1e-4,
            optimizer_name="adam",
            verbose=False,
        )

        # Score the restored best-checkpoint model on all three splits.
        train_f1, *_ = evaluate_metrics(model, train_loader, predict, device)
        val_f1, *_ = evaluate_metrics(model, val_loader, predict, device)
        test_f1, *_ = evaluate_metrics(model, test_loader, predict, device)
        history = model.history
        n_epochs = len(history["train_loss"])

        row = {
            "run": run_name,
            "learning_rate": lr,
            "dropout": dropout,
            "architecture": arch_name,
            "hidden_dims": list(hidden_dims),
            "epochs": n_epochs,
            "train_f1": float(train_f1),
            "val_f1": float(val_f1),
            "test_f1": float(test_f1),
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "best_val_loss": min(history["val_loss"]),
        }
        results.append(row)
        print(
            f"{run_name}: epochs={n_epochs} "
            f"train F1={train_f1:.4f} val F1={val_f1:.4f} test F1={test_f1:.4f}"
        )

        plot_loss_curves(
            history,
            title=f"Loss curves: {run_name}",
            out_path=plot_dir / f"{run_name}.png",
        )
        with open(out_dir / f"{run_name}_history.json", "w") as f_hist:
            json.dump(history, f_hist)

    # Rank by validation F1: that is the metric used to pick the submitted model.
    # Test F1 is logged for the report but is not used for selection.
    results_sorted = sorted(results, key=lambda r: r["val_f1"], reverse=True)
    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "run",
                "learning_rate",
                "dropout",
                "architecture",
                "hidden_dims",
                "epochs",
                "train_f1",
                "val_f1",
                "test_f1",
                "final_train_loss",
                "final_val_loss",
                "best_val_loss",
            ],
        )
        writer.writeheader()
        for row in results_sorted:
            writer.writerow(row)

    with open(out_dir / "results.json", "w") as f_json:
        json.dump(results_sorted, f_json, indent=2)

    best = results_sorted[0]
    print("\nBest run by validation weighted F1:")
    print(json.dumps(best, indent=2))
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
