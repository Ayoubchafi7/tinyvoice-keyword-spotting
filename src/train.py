"""Train a small CNN on the MFCC features from ``src/features.py``.

Step 4 of the project. The network is written by hand with numpy,
like the spectrogram and the MFCCs before it, so that every layer
can be explained and checked -- and so that no large deep-learning
framework has to be installed for this first model. The architecture
is deliberately small, because the model should later fit on a
microcontroller:

    input            98 x 13 x 1    MFCCs (98 frames, 13 coefficients)
    convolution      16 filters, 5 x 5, padding 2, ReLU
    max pooling      2 x 2          -> 49 x 6 x 16
    convolution      32 filters, 3 x 3, padding 1, ReLU
    max pooling      2 x 2          -> 24 x 3 x 32
    fully connected  64 units, ReLU, dropout while training
    fully connected  6 units        one score per command
    softmax                         scores -> probabilities

A convolution slides a small filter over the MFCC table and learns
local patterns, for example "energy rises here, then this formant
appears". Pooling halves the size twice, which keeps the model small
and makes it a little tolerant to the exact position of the word in
the clip. The same tolerance is trained directly: while training,
each clip is shifted in time by a random number of frames, because
the word is not always in the middle of the one-second clip.

Honest evaluation rules used here:

- The train / validation / test split is the speaker-based split of
  the dataset, so no voice appears in two sets.
- The standardisation values (mean and standard deviation per MFCC
  coefficient) come from the training data only.
- The epoch with the best validation accuracy is kept. The test set
  is only evaluated once, at the very end, and is never used to
  choose settings.

Dataset: Google Speech Commands v0.02, CC BY 4.0 (see README.md).
Only numpy and matplotlib are used (BSD / PSF-style licences).
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no display needed
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import (
    COMMANDS,
    DEFAULT_DATA_DIR,
    TESTING_LIST,
    VALIDATION_LIST,
    find_samples,
    read_split_list,
    which_set,
)
from src.features import mfcc_for_file

DEFAULT_MODEL_PATH = Path("models") / "tinyvoice_cnn.npz"
DEFAULT_OUTPUT_DIR = Path("docs") / "images"

# Training settings. They are named constants so that a run can be
# repeated exactly and so the effect of changing one value is clear.
SEED = 42
EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3  # fraction of the 64 units switched off in training
MAX_TIME_SHIFT = 10  # frames (10 ms each), so up to 100 ms each way

SOURCE_NOTE = "Google Speech Commands v0.02 (CC BY 4.0)"


# ----------------------------------------------------------------------
# Data: file lists, MFCC cache, standardisation
# ----------------------------------------------------------------------

def split_files(
    data_dir: Path,
) -> dict[str, tuple[list[Path], np.ndarray]]:
    """Return the clip paths and labels for train/validation/test.

    The label of a clip is the index of its command in ``COMMANDS``,
    the same fixed order everywhere in the project. The split uses
    the dataset list files when they exist and the official hash
    rule from ``src/dataset.py`` otherwise.
    """
    samples = find_samples(data_dir)
    validation = read_split_list(data_dir, VALIDATION_LIST)
    testing = read_split_list(data_dir, TESTING_LIST)
    use_hash_rule = not validation and not testing

    result: dict[str, tuple[list[Path], list[int]]] = {
        "train": ([], []),
        "validation": ([], []),
        "test": ([], []),
    }
    for label, command in enumerate(COMMANDS):
        for file_path in samples[command]:
            if use_hash_rule:
                split = which_set(file_path.name)
            elif f"{command}/{file_path.name}" in validation:
                split = "validation"
            elif f"{command}/{file_path.name}" in testing:
                split = "test"
            else:
                split = "train"
            paths, labels = result[split]
            paths.append(file_path)
            labels.append(label)
    return {
        split: (paths, np.array(labels, dtype=np.int64))
        for split, (paths, labels) in result.items()
    }


def load_or_compute_features(
    data_dir: Path, cache_path: Path
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return MFCCs and labels per split, using a cache file.

    Computing the MFCCs of all clips takes a few minutes, so the
    result is stored in ``cache_path`` (inside the git-ignored
    ``data/`` folder). The cache is only reused when it contains
    exactly the same clip list as the dataset folder, so a changed
    dataset can never silently reuse old features.
    """
    splits = split_files(data_dir)
    relative_paths = [
        f"{command}/{path.name}"
        for split in ("train", "validation", "test")
        for path in splits[split][0]
        for command in [path.parent.name]
    ]

    if cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        if list(cached["paths"]) == relative_paths:
            print(f"Using cached MFCC features from {cache_path}")
            features, labels, split_names = (
                cached["features"],
                cached["labels"],
                cached["splits"],
            )
            return {
                split: (
                    features[split_names == split],
                    labels[split_names == split],
                )
                for split in ("train", "validation", "test")
            }
        print("Cached features do not match the dataset, recomputing.")

    all_features: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_splits: list[str] = []
    total = sum(len(paths) for paths, _ in splits.values())
    done = 0
    for split in ("train", "validation", "test"):
        paths, labels = splits[split]
        for file_path in paths:
            all_features.append(mfcc_for_file(file_path).astype(np.float32))
            done += 1
            if done % 2000 == 0 or done == total:
                print(f"  MFCC features: {done}/{total} clips")
        all_labels.append(labels)
        all_splits.extend([split] * len(paths))

    features = np.array(all_features, dtype=np.float32)
    labels = np.concatenate(all_labels)
    split_names = np.array(all_splits)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        features=features,
        labels=labels,
        splits=split_names,
        paths=np.array(relative_paths),
    )
    print(f"Wrote feature cache to {cache_path}")
    return {
        split: (
            features[split_names == split],
            labels[split_names == split],
        )
        for split in ("train", "validation", "test")
    }


def standardisation_values(
    train_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation per MFCC coefficient (train only).

    Coefficient 0 (overall energy) is much larger in magnitude than
    the others; without standardisation it would dominate the input.
    The values must come from the training data only, otherwise
    information from the test set would leak into the model.
    """
    mean = train_features.mean(axis=(0, 1))
    std = train_features.std(axis=(0, 1))
    # A constant coefficient would have std 0; never divide by zero.
    std = np.maximum(std, 1e-6)
    return mean.astype(np.float32), std.astype(np.float32)


def standardise(
    features: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Apply the training standardisation and add the channel axis.

    Input shape (clips, 98, 13) becomes (clips, 98, 13, 1): the CNN
    expects one channel, like a greyscale picture.
    """
    return ((features - mean) / std).astype(np.float32)[..., np.newaxis]


def shift_in_time(
    batch: np.ndarray, rng: np.random.Generator, max_shift: int
) -> np.ndarray:
    """Shift each clip in a batch by a random number of frames.

    The word is not always centred in the clip, so the model should
    not learn one exact position. Vacated frames are filled with 0,
    which after standardisation is the average value. Only used for
    training batches, never for validation or test data.
    """
    if max_shift <= 0:
        return batch
    shifted = np.zeros_like(batch)
    for index in range(len(batch)):
        shift = int(rng.integers(-max_shift, max_shift + 1))
        if shift > 0:
            shifted[index, shift:] = batch[index, :-shift]
        elif shift < 0:
            shifted[index, :shift] = batch[index, -shift:]
        else:
            shifted[index] = batch[index]
    return shifted


# ----------------------------------------------------------------------
# Layers, written out by hand
# ----------------------------------------------------------------------

def conv2d_forward(
    inputs: np.ndarray, weights: np.ndarray, biases: np.ndarray, padding: int
) -> tuple[np.ndarray, tuple]:
    """2-D convolution, stride 1, same height/width via zero padding.

    ``inputs`` has shape (batch, height, width, channels_in) and
    ``weights`` shape (kernel_h, kernel_w, channels_in, filters).
    The implementation collects every kernel-sized window of the
    input into a table (often called im2col) and then does one
    matrix multiplication, which is much faster in numpy than loops
    over positions.
    """
    batch, height, width, _ = inputs.shape
    kernel_h, kernel_w, _, filters = weights.shape
    padded = np.pad(
        inputs, ((0, 0), (padding, padding), (padding, padding), (0, 0))
    )
    # A view of all kernel-sized windows, no data is copied yet.
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_h, kernel_w), axis=(1, 2)
    )
    # windows: (batch, height, width, channels, kernel_h, kernel_w)
    columns = windows.transpose(0, 1, 2, 4, 5, 3).reshape(
        batch * height * width, -1
    )
    output = columns @ weights.reshape(-1, filters) + biases
    output = output.reshape(batch, height, width, filters)
    cache = (inputs.shape, columns, weights, padding)
    return output.astype(np.float32), cache


def conv2d_backward(
    grad_output: np.ndarray, cache: tuple
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gradients of the convolution for input, weights and biases."""
    input_shape, columns, weights, padding = cache
    batch, height, width, channels = input_shape
    kernel_h, kernel_w, _, filters = weights.shape
    grad_flat = grad_output.reshape(batch * height * width, filters)

    grad_weights = (columns.T @ grad_flat).reshape(weights.shape)
    grad_biases = grad_flat.sum(axis=0)

    # Send the gradient back through the windows: each input pixel
    # contributed to kernel_h * kernel_w output positions, so its
    # gradient is the sum of those contributions.
    grad_columns = (grad_flat @ weights.reshape(-1, filters).T).reshape(
        batch, height, width, kernel_h, kernel_w, channels
    )
    grad_padded = np.zeros(
        (batch, height + 2 * padding, width + 2 * padding, channels),
        dtype=np.float32,
    )
    for row in range(kernel_h):
        for col in range(kernel_w):
            grad_padded[:, row : row + height, col : col + width] += (
                grad_columns[:, :, :, row, col]
            )
    grad_input = grad_padded[
        :, padding : padding + height, padding : padding + width
    ]
    return (
        grad_input.astype(np.float32),
        grad_weights.astype(np.float32),
        grad_biases.astype(np.float32),
    )


def maxpool2d_forward(
    inputs: np.ndarray,
) -> tuple[np.ndarray, tuple]:
    """2 x 2 max pooling: keep the largest of each 2 x 2 block.

    An odd height or width loses its last row/column (98 x 13
    becomes 49 x 6), which is fine here.
    """
    batch, height, width, channels = inputs.shape
    out_h, out_w = height // 2, width // 2
    cropped = inputs[:, : 2 * out_h, : 2 * out_w]
    blocks = cropped.reshape(batch, out_h, 2, out_w, 2, channels)
    blocks = blocks.transpose(0, 1, 3, 2, 4, 5).reshape(
        batch, out_h, out_w, 4, channels
    )
    winners = blocks.argmax(axis=3)  # which of the 4 positions won
    output = blocks.max(axis=3)
    cache = (inputs.shape, winners)
    return output.astype(np.float32), cache


def maxpool2d_backward(
    grad_output: np.ndarray, cache: tuple
) -> np.ndarray:
    """Route each gradient to the position that won its block."""
    input_shape, winners = cache
    batch, height, width, channels = input_shape
    out_h, out_w = height // 2, width // 2
    grad_blocks = np.zeros(
        (batch, out_h, out_w, 4, channels), dtype=np.float32
    )
    for position in range(4):
        mask = winners == position
        grad_blocks[:, :, :, position] = np.where(
            mask, grad_output, 0.0
        )
    grad_cropped = grad_blocks.reshape(
        batch, out_h, out_w, 2, 2, channels
    ).transpose(0, 1, 3, 2, 4, 5).reshape(
        batch, 2 * out_h, 2 * out_w, channels
    )
    grad_input = np.zeros(input_shape, dtype=np.float32)
    grad_input[:, : 2 * out_h, : 2 * out_w] = grad_cropped
    return grad_input


def relu(values: np.ndarray) -> np.ndarray:
    """ReLU activation: negative values become 0, positive stay."""
    return np.maximum(values, 0.0)


def softmax(scores: np.ndarray) -> np.ndarray:
    """Turn one score per command into probabilities that sum to 1."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------
# The small CNN
# ----------------------------------------------------------------------

class SmallCNN:
    """The network described in the module docstring.

    All learnable numbers live in ``self.params`` as a dictionary of
    numpy arrays, which makes saving, loading and the optimiser
    simple. ``forward`` remembers the intermediate values that
    ``backward`` needs for the gradients (backpropagation).
    """

    def __init__(
        self,
        input_shape: tuple[int, int, int] = (98, 13, 1),
        num_classes: int = len(COMMANDS),
        seed: int = SEED,
        conv1_filters: int = 16,
        conv2_filters: int = 32,
        dense_units: int = 64,
    ) -> None:
        # The three sizes are options so a smaller variant (step 6)
        # can reuse exactly the same code with fewer filters/units.
        # The defaults are the first model from step 4.
        rng = np.random.default_rng(seed)
        height, width, channels = input_shape

        def he_weights(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
            # He initialisation: random weights scaled by the number
            # of inputs, so activations neither explode nor vanish
            # at the start of training.
            scale = np.sqrt(2.0 / fan_in)
            return (rng.standard_normal(shape) * scale).astype(np.float32)

        # Size after the two pooling steps, for the dense layer.
        pooled_h = (height // 2) // 2
        pooled_w = (width // 2) // 2
        flattened = pooled_h * pooled_w * conv2_filters

        self.input_shape = input_shape
        self.num_classes = num_classes
        self.conv1_filters = conv1_filters
        self.conv2_filters = conv2_filters
        self.dense_units = dense_units
        self.params: dict[str, np.ndarray] = {
            "conv1_w": he_weights(
                (5, 5, channels, conv1_filters), 5 * 5 * channels
            ),
            "conv1_b": np.zeros(conv1_filters, dtype=np.float32),
            "conv2_w": he_weights(
                (3, 3, conv1_filters, conv2_filters), 3 * 3 * conv1_filters
            ),
            "conv2_b": np.zeros(conv2_filters, dtype=np.float32),
            "dense1_w": he_weights((flattened, dense_units), flattened),
            "dense1_b": np.zeros(dense_units, dtype=np.float32),
            "dense2_w": he_weights((dense_units, num_classes), dense_units),
            "dense2_b": np.zeros(num_classes, dtype=np.float32),
        }
        self._cache: dict = {}

    def parameter_count(self) -> int:
        """Total number of learnable numbers in the model."""
        return int(sum(values.size for values in self.params.values()))

    def forward(
        self,
        inputs: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return class probabilities for a batch of MFCC tables."""
        params = self.params
        cache: dict = {}

        conv1, cache["conv1"] = conv2d_forward(
            inputs, params["conv1_w"], params["conv1_b"], padding=2
        )
        cache["conv1_out"] = conv1
        pool1, cache["pool1"] = maxpool2d_forward(relu(conv1))

        conv2, cache["conv2"] = conv2d_forward(
            pool1, params["conv2_w"], params["conv2_b"], padding=1
        )
        cache["conv2_out"] = conv2
        pool2, cache["pool2"] = maxpool2d_forward(relu(conv2))

        flat = pool2.reshape(len(inputs), -1)
        cache["flat_shape"] = pool2.shape
        cache["flat"] = flat

        hidden = relu(flat @ params["dense1_w"] + params["dense1_b"])
        cache["hidden_before_dropout"] = hidden
        if training and DROPOUT_RATE > 0:
            # Dropout: switch off a random part of the units so the
            # network cannot rely on single units. The survivors are
            # scaled up so the average size stays the same.
            if rng is None:
                raise ValueError("Dropout in training needs a random generator")
            keep = (rng.random(hidden.shape) >= DROPOUT_RATE).astype(
                np.float32
            )
            cache["dropout_mask"] = keep / (1.0 - DROPOUT_RATE)
            hidden = hidden * cache["dropout_mask"]
        else:
            cache["dropout_mask"] = None
        cache["hidden"] = hidden

        scores = hidden @ params["dense2_w"] + params["dense2_b"]
        self._cache = cache
        return softmax(scores.astype(np.float64)).astype(np.float32)

    def backward(self, grad_scores: np.ndarray) -> dict[str, np.ndarray]:
        """Gradients of the loss for every parameter (backpropagation)."""
        params, cache = self.params, self._cache
        grads: dict[str, np.ndarray] = {}

        grads["dense2_w"] = cache["hidden"].T @ grad_scores
        grads["dense2_b"] = grad_scores.sum(axis=0)
        grad_hidden = grad_scores @ params["dense2_w"].T
        if cache["dropout_mask"] is not None:
            grad_hidden = grad_hidden * cache["dropout_mask"]
        # ReLU passes the gradient only where the value was positive.
        grad_hidden = grad_hidden * (cache["hidden_before_dropout"] > 0)

        grads["dense1_w"] = cache["flat"].T @ grad_hidden
        grads["dense1_b"] = grad_hidden.sum(axis=0)
        grad_pool2 = (grad_hidden @ params["dense1_w"].T).reshape(
            cache["flat_shape"]
        )

        grad_conv2 = maxpool2d_backward(grad_pool2, cache["pool2"])
        grad_conv2 = grad_conv2 * (cache["conv2_out"] > 0)
        grad_pool1, grads["conv2_w"], grads["conv2_b"] = conv2d_backward(
            grad_conv2, cache["conv2"]
        )

        grad_conv1 = maxpool2d_backward(grad_pool1, cache["pool1"])
        grad_conv1 = grad_conv1 * (cache["conv1_out"] > 0)
        _, grads["conv1_w"], grads["conv1_b"] = conv2d_backward(
            grad_conv1, cache["conv1"]
        )
        return {name: grad.astype(np.float32) for name, grad in grads.items()}

    def predict(self, inputs: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Predicted command index for every clip in ``inputs``."""
        predictions = []
        for start in range(0, len(inputs), batch_size):
            probabilities = self.forward(inputs[start : start + batch_size])
            predictions.append(probabilities.argmax(axis=1))
        return np.concatenate(predictions)


def loss_and_gradient(
    probabilities: np.ndarray, labels: np.ndarray
) -> tuple[float, np.ndarray]:
    """Cross-entropy loss and its gradient w.r.t. the class scores.

    The loss is the average negative log-probability of the correct
    command: small when the model is confident and right, large when
    it is confident and wrong. For softmax + cross-entropy the
    gradient has the simple form (probabilities - one-hot label),
    divided by the batch size.
    """
    batch = len(labels)
    correct = np.clip(
        probabilities[np.arange(batch), labels], 1e-12, 1.0
    )
    loss = float(-np.log(correct).mean())
    grad_scores = probabilities.copy()
    grad_scores[np.arange(batch), labels] -= 1.0
    grad_scores /= batch
    return loss, grad_scores.astype(np.float32)


class Adam:
    """Adam optimiser: adapts the step size per parameter.

    It keeps a running average of the gradient (momentum) and of the
    squared gradient, so parameters with consistently large gradients
    get smaller steps and the others larger ones. This trains much
    more reliably than plain gradient descent for a first model.
    """

    def __init__(self, params: dict[str, np.ndarray], learning_rate: float):
        self.learning_rate = learning_rate
        self.step_count = 0
        self.momentum = {name: np.zeros_like(v) for name, v in params.items()}
        self.squared = {name: np.zeros_like(v) for name, v in params.items()}

    def step(
        self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]
    ) -> None:
        self.step_count += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        for name in params:
            grad = grads[name]
            self.momentum[name] = (
                beta1 * self.momentum[name] + (1 - beta1) * grad
            )
            self.squared[name] = (
                beta2 * self.squared[name] + (1 - beta2) * grad**2
            )
            # Correct the bias of the running averages at the start.
            momentum_hat = self.momentum[name] / (1 - beta1**self.step_count)
            squared_hat = self.squared[name] / (1 - beta2**self.step_count)
            params[name] -= (
                self.learning_rate
                * momentum_hat
                / (np.sqrt(squared_hat) + epsilon)
            ).astype(np.float32)


# ----------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------

def accuracy(model: SmallCNN, inputs: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of clips whose command is predicted correctly."""
    return float((model.predict(inputs) == labels).mean())


def confusion_matrix(
    labels: np.ndarray, predictions: np.ndarray, num_classes: int
) -> np.ndarray:
    """Table of true command (rows) against predicted command (columns)."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, predicted in zip(labels, predictions):
        matrix[true_label, predicted] += 1
    return matrix


def train_model(
    train_inputs: np.ndarray,
    train_labels: np.ndarray,
    validation_inputs: np.ndarray,
    validation_labels: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    seed: int = SEED,
    conv1_filters: int = 16,
    conv2_filters: int = 32,
    dense_units: int = 64,
) -> tuple[SmallCNN, dict[str, list[float]]]:
    """Train the CNN and keep the epoch with the best validation score.

    One epoch is one pass over all training clips, in shuffled
    batches. After each epoch the validation accuracy is measured;
    the parameters of the best epoch are restored at the end, so a
    late overfitted epoch cannot make the final model worse.
    """
    rng = np.random.default_rng(seed)
    model = SmallCNN(
        input_shape=train_inputs.shape[1:],
        seed=seed,
        conv1_filters=conv1_filters,
        conv2_filters=conv2_filters,
        dense_units=dense_units,
    )
    optimiser = Adam(model.params, learning_rate)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
    }
    best_validation = -1.0
    best_params = copy.deepcopy(model.params)

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train_labels))
        epoch_loss, epoch_correct = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch_index = order[start : start + batch_size]
            batch = shift_in_time(
                train_inputs[batch_index], rng, MAX_TIME_SHIFT
            )
            labels = train_labels[batch_index]
            probabilities = model.forward(batch, training=True, rng=rng)
            loss, grad_scores = loss_and_gradient(probabilities, labels)
            optimiser.step(model.params, model.backward(grad_scores))
            epoch_loss += loss * len(labels)
            epoch_correct += int(
                (probabilities.argmax(axis=1) == labels).sum()
            )

        validation = accuracy(model, validation_inputs, validation_labels)
        history["train_loss"].append(epoch_loss / len(train_labels))
        history["train_accuracy"].append(epoch_correct / len(train_labels))
        history["validation_accuracy"].append(validation)
        print(
            f"Epoch {epoch:2d}/{epochs}: "
            f"loss {history['train_loss'][-1]:.4f}, "
            f"train accuracy {history['train_accuracy'][-1]:.4f}, "
            f"validation accuracy {validation:.4f}"
        )
        if validation > best_validation:
            best_validation = validation
            best_params = copy.deepcopy(model.params)

    model.params = best_params
    return model, history


def save_model(
    model: SmallCNN, mean: np.ndarray, std: np.ndarray, path: Path
) -> Path:
    """Save parameters plus standardisation values to one .npz file.

    The standardisation belongs to the model: a new clip must be
    transformed with exactly the same mean and standard deviation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        **model.params,
        mean=mean,
        std=std,
        commands=np.array(COMMANDS),
        input_shape=np.array(model.input_shape),
    )
    return path


def load_model(path: Path) -> tuple[SmallCNN, np.ndarray, np.ndarray]:
    """Load a model saved with ``save_model``."""
    saved = np.load(path, allow_pickle=False)
    # The layer sizes are read from the saved weight shapes, so both
    # the first model and a smaller variant load with the same code.
    model = SmallCNN(
        input_shape=tuple(int(v) for v in saved["input_shape"]),
        num_classes=len(saved["commands"]),
        conv1_filters=int(saved["conv1_w"].shape[-1]),
        conv2_filters=int(saved["conv2_w"].shape[-1]),
        dense_units=int(saved["dense1_w"].shape[1]),
    )
    for name in model.params:
        model.params[name] = saved[name].astype(np.float32)
    return model, saved["mean"], saved["std"]


def plot_training(
    history: dict[str, list[float]],
    matrix: np.ndarray,
    test_accuracy: float,
    output_path: Path,
) -> Path:
    """Draw loss/accuracy curves and the test confusion matrix."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    axes[0].plot(epochs, history["train_loss"], marker="o")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("Training loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        epochs,
        [100 * v for v in history["train_accuracy"]],
        marker="o",
        label="train (with time shift)",
    )
    axes[1].plot(
        epochs,
        [100 * v for v in history["validation_accuracy"]],
        marker="o",
        label="validation",
    )
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy [%]")
    axes[1].set_title("Accuracy per epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    image = axes[2].imshow(matrix, cmap="Blues")
    axes[2].set_xticks(range(len(COMMANDS)), COMMANDS, rotation=45)
    axes[2].set_yticks(range(len(COMMANDS)), COMMANDS)
    axes[2].set_xlabel("predicted command")
    axes[2].set_ylabel("true command")
    axes[2].set_title(f"Test confusion matrix\naccuracy {100 * test_accuracy:.2f} %")
    for row in range(len(COMMANDS)):
        for col in range(len(COMMANDS)):
            colour = "white" if matrix[row, col] > matrix.max() / 2 else "black"
            axes[2].text(
                col, row, str(matrix[row, col]),
                ha="center", va="center", fontsize=8, color=colour,
            )
    fig.colorbar(image, ax=axes[2], shrink=0.85)

    fig.suptitle("Small CNN on MFCC features: training and test result")
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the small CNN on MFCC features and "
        "measure its accuracy on the test set."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Only train and validate, do not touch the test set "
        "(for trying settings without tuning on the test result).",
    )
    args = parser.parse_args()

    cache_path = args.data_dir.parent / "mfcc_cache.npz"
    data = load_or_compute_features(args.data_dir, cache_path)
    for split, (features, _) in data.items():
        print(f"{split}: {len(features)} clips")

    mean, std = standardisation_values(data["train"][0])
    inputs = {
        split: standardise(features, mean, std)
        for split, (features, _) in data.items()
    }
    labels = {split: values[1] for split, values in data.items()}

    model, history = train_model(
        inputs["train"],
        labels["train"],
        inputs["validation"],
        labels["validation"],
        epochs=args.epochs,
    )
    print(f"Model parameters: {model.parameter_count()}")
    print(
        "Best validation accuracy: "
        f"{max(history['validation_accuracy']):.4f}"
    )
    saved = save_model(model, mean, std, args.model_path)
    print(f"Wrote model to {saved}")

    if args.skip_test:
        print("Test set not evaluated (--skip-test).")
        return

    # The test set is used exactly once, here at the end.
    predictions = model.predict(inputs["test"])
    test_accuracy = float((predictions == labels["test"]).mean())
    matrix = confusion_matrix(labels["test"], predictions, len(COMMANDS))
    print(f"Test accuracy: {test_accuracy:.4f} "
          f"({int((predictions == labels['test']).sum())}/"
          f"{len(labels['test'])} clips)")
    for index, command in enumerate(COMMANDS):
        per_class = matrix[index, index] / matrix[index].sum()
        print(f"  {command:<6} {per_class:.4f} "
              f"({matrix[index, index]}/{matrix[index].sum()})")

    picture = plot_training(
        history, matrix, test_accuracy, args.output_dir / "training.png"
    )
    print(f"Wrote {picture}")


if __name__ == "__main__":
    main()
