"""
Bag-of-words MLP for multi-label relation classification.

The model maps a 942-dimensional word-count vector to one logit per relation.
A logit > 0 is treated as a positive prediction, which is equivalent to a
sigmoid probability above 0.5.

This is a multi-label problem: one user query can mention several relations
(or none). Each output unit is an independent binary decision, so the last
layer has one logit per relation rather than a softmax over a single class.

Typical pipeline:
    1. preprocess.py turns a query into a CountVectorizer bag-of-words vector.
    2. BoWClassifier.forward() applies log1p, then a stack of Linear / LayerNorm
       / ReLU / Dropout layers, and returns raw logits.
    3. predict() converts those logits into 0/1 labels for evaluation.
"""

from typing import Sequence

import torch
from torch import nn

# Architecture used by get_best_model() and the saved best_model.pt weights.
# These values are filled in after the hyper-parameter search in experiments.py.
# Hidden sizes 512 -> 256 -> 128 gradually compress the 942-d bag-of-words input
# before the final linear map onto the 19 relation labels.
BEST_HIDDEN_DIMS = (512, 256, 128)
# Dropout 0.5 randomly zeros half of the hidden activations during training,
# which was the strongest regularizer in the hyper-parameter search.
BEST_DROPOUT = 0.5
# LayerNorm after each hidden linear layer stabilizes training on sparse counts.
BEST_USE_LAYER_NORM = True


class BoWClassifier(nn.Module):
    """Feed-forward multi-label classifier over bag-of-words inputs.

    Each hidden block is:
        Linear -> (optional LayerNorm) -> ReLU -> (optional Dropout)
    The last layer is a Linear map from the final hidden size to num_labels
    logits. There is no sigmoid here: BCEWithLogitsLoss applies it internally
    during training, and predict() thresholds the logits at 0.
    """

    def __init__(
        self,
        input_size: int,
        num_labels: int,
        hidden_dims: Sequence[int] = BEST_HIDDEN_DIMS,
        dropout: float = BEST_DROPOUT,
        use_layer_norm: bool = BEST_USE_LAYER_NORM,
    ):
        super().__init__()
        # Store the constructor arguments so experiments and checkpoints can
        # reconstruct the same architecture later.
        self.num_labels = num_labels
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.use_layer_norm = use_layer_norm

        # Build the hidden stack dynamically so experiments can try "small",
        # "medium", and "deep" architectures without duplicating class code.
        layers: list[nn.Module] = []
        prev_size = input_size
        for hidden_size in self.hidden_dims:
            # Affine transform: previous width -> this hidden width.
            layers.append(nn.Linear(prev_size, hidden_size))
            # LayerNorm is applied to the hidden activations, before ReLU.
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_size))
            # ReLU keeps the network nonlinear; without it the stack would
            # collapse to a single linear map.
            layers.append(nn.ReLU())
            # Dropout is disabled automatically when the model is in eval mode.
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        # Final linear layer: one unconstrained logit per relation label.
        layers.append(nn.Linear(prev_size, num_labels))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of bag-of-words counts to per-label logits.

        Args:
            x: Float tensor of shape (batch_size, input_size). Each row is a
               raw word-count vector from CountVectorizer.

        Returns:
            Logits of shape (batch_size, num_labels). Positive values mean the
            corresponding relation is predicted as present.
        """
        # log1p dampens high raw counts while keeping a zero count at zero.
        # Without this, a few very frequent words can dominate the first layer.
        x = torch.log1p(x)
        return self.network(x)


def get_best_model(input_size, num_labels):
    """Return a fresh model whose architecture matches best_model.pt.

    eval.py and the autograder call this, then load best_model.pt into the
    returned module. The hidden sizes, dropout, and LayerNorm flag must stay
    identical to the checkpoint that was saved after training.
    """
    return BoWClassifier(
        input_size=input_size,
        num_labels=num_labels,
        hidden_dims=BEST_HIDDEN_DIMS,
        dropout=BEST_DROPOUT,
        use_layer_norm=BEST_USE_LAYER_NORM,
    )


def predict(model_output):
    """
    Converts model output to class predictions.
    Args:
        model_output: Output from model.forward(x)
    Returns:
        predictions: Tensor of predicted class labels
    """
    # Model outputs logits; logit > 0 iff sigmoid probability > 0.5.
    # The comparison is element-wise, so each relation is decided independently.
    return model_output > 0
