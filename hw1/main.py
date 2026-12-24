"""
Main script for training a Bag-of-Words classifier.

This script loads data, sets up the model, and trains it using the specified
training and validation datasets.

End-to-end flow:
    1. Parse command-line hyper-parameters (defaults match the best search run).
    2. Seed Python, NumPy, and PyTorch so a rerun is as reproducible as possible.
    3. Load the label list and the fitted CountVectorizer.
    4. Convert train/val CSVs into bag-of-words tensors and DataLoaders.
    5. Build BoWClassifier and call train.train_model(), which writes best_model.pt.

Typical usage:
    python main.py
    python main.py --learning_rate 0.001 --dropout 0.5 --hidden_dims 512,256,128
"""

import argparse
import random

import joblib
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from preprocess import get_data
from model import BoWClassifier, predict
from train import train_model


def set_seed(seed: int = 243) -> None:
    """Fix random number generators used by shuffling and weight initialization.

    Full bitwise reproducibility is not guaranteed on GPU, but seeding still
    makes repeated runs much more comparable.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_arguments():
    """Parse command line arguments for training the classifier.

    Defaults are the hyper-parameters selected by the grid search:
    learning rate 1e-3, dropout 0.5, hidden sizes 512-256-128, Adam,
    weight decay 1e-4, and early stopping after 8 epochs without improvement.
    """
    parser = argparse.ArgumentParser(description="Train a Bag-of-Words classifier")
    parser.add_argument("--train_path", default="./data/train.csv", help="Path to training data CSV file")
    parser.add_argument("--val_path", default="./data/val.csv", help="Path to validation data CSV file")
    parser.add_argument("--labels_path", default="./data/all_labels.csv", help="Path to labels CSV file")
    parser.add_argument("--vectorizer_path", default="./vectorizer.joblib", help="Path to saved vectorizer")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Optimizer learning rate")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout probability")
    parser.add_argument("--hidden_dims", default="512,256,128", help="Comma-separated hidden layer sizes")
    parser.add_argument("--epochs", type=int, default=80, help="Maximum training epochs")
    parser.add_argument("--patience", type=int, default=8, help="Early-stopping patience")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="L2 weight decay")
    parser.add_argument("--optimizer", default="adam", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--save_path", default="best_model.pt", help="Where to save the best weights")
    parser.add_argument("--seed", type=int, default=243)
    return parser.parse_args()


def load_labels_and_vectorizer(args):
    """Load labels and create label mapping, then load the vectorizer.

    all_labels.csv has one relation name per line. The mapping from name to
    integer index must stay consistent with the columns of the multi-hot
    target tensors produced by preprocess.get_data().

    The vectorizer was fit on the training utterances only (see preprocess.py)
    and is reused unchanged for validation, test, and hidden evaluation data.
    """
    with open(args.labels_path) as f_labels:
        labels = [line.strip() for line in f_labels if line.strip()]
    label_to_id = {label: i for i, label in enumerate(labels)}
    bow_vectorizer = joblib.load(args.vectorizer_path)
    return label_to_id, bow_vectorizer


def prepare_data_loaders(args, bow_vectorizer, label_to_id, batch_size=32):
    """Load training and validation data and create data loaders.

    get_data() lemmatizes each utterance, applies the fitted vectorizer, and
    converts the space-separated CORE RELATIONS field into a multi-hot vector.

    The training loader is shuffled so mini-batches change every epoch.
    The validation loader is not shuffled; order does not affect the metrics.
    """
    x_train, y_train = get_data(
        args.train_path, bow_vectorizer, include_y=True, label_to_id=label_to_id
    )
    x_val, y_val = get_data(
        args.val_path, bow_vectorizer, include_y=True, label_to_id=label_to_id
    )

    train_dataset = TensorDataset(x_train, y_train)
    val_dataset = TensorDataset(x_val, y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def main():
    """Main function to train the BoW classifier."""
    args = parse_arguments()
    set_seed(args.seed)

    label_to_id, bow_vectorizer = load_labels_and_vectorizer(args)
    train_loader, val_loader = prepare_data_loaders(
        args, bow_vectorizer, label_to_id, batch_size=args.batch_size
    )

    # "512,256,128" -> (512, 256, 128). Empty pieces from a trailing comma
    # are ignored so the flag is a bit more forgiving.
    hidden_dims = tuple(int(x) for x in args.hidden_dims.split(",") if x.strip())
    # Input width is the fitted vocabulary size (942 for the provided vectorizer).
    input_size = len(bow_vectorizer.vocabulary_)
    # One output logit per relation in all_labels.csv (19 labels).
    num_labels = len(label_to_id)
    bow_model = BoWClassifier(
        input_size=input_size,
        num_labels=num_labels,
        hidden_dims=hidden_dims,
        dropout=args.dropout,
        use_layer_norm=True,
    )

    # Prefer a GPU when one is visible; training still works on CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    train_model(
        bow_model,
        predict,
        train_loader,
        val_loader,
        device,
        save_path=args.save_path,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        patience=args.patience,
        weight_decay=args.weight_decay,
        optimizer_name=args.optimizer,
    )


if __name__ == "__main__":
    main()
