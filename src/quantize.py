"""Int8 quantisation of the trained models, by hand (step 7).

The trained parameters are float32 numbers: 4 bytes each. The first
model needs 597.5 KB that way, the small model 150.3 KB. A
microcontroller has little memory, so this step stores every
parameter as an int8 number instead: 1 byte each, a whole number
between -127 and 127.

How it works, per weight tensor:

1. For every output channel (every filter / every dense unit) find
   the largest absolute value. The scale is that maximum / 127.
2. Divide every weight in the channel by the scale and round to a
   whole number. That is the stored int8 value.
3. To use the model again, multiply the int8 values by the scale
   (dequantise). The result is close to the original weight, but
   not exact: small weights become 0, and every weight is rounded
   to a multiple of the scale.

Biases are tiny (one number per channel), so they get one scale for
the whole bias vector instead of one per channel.

Honest limits: this is the *principle* of int8 quantisation, written
with numpy so every step can be explained. It is not a TensorFlow
Lite file, and inference here still runs in float after
dequantising -- on real hardware the arithmetic itself would also
be int8, which can change the result a little more. What we can
measure honestly here is the storage size (1 byte per parameter
plus the float32 scales) and the accuracy after quantising the
weights, on the same test set as before. Nothing is retrained;
the test set is only reported, not used to choose settings.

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

from src.dataset import DEFAULT_DATA_DIR
from src.shrink_model import SMALL_MODEL_PATH
from src.train import (
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    SOURCE_NOTE,
    SmallCNN,
    accuracy,
    load_model,
    load_or_compute_features,
    standardise,
)

# Symmetric int8 range. -128 is left out so that +127 and -127 are
# mirror images and zero stays exactly zero.
INT8_MAX = 127


def quantise_per_channel(
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantise a weight tensor to int8, one scale per output channel.

    The last axis is the output channel (filters for a convolution,
    units for a dense layer). Returns (int8 values, float32 scales),
    one scale per channel. A channel that is all zeros gets scale
    1.0, so dequantising still gives zeros instead of dividing by 0.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim < 2:
        raise ValueError(
            "Per-channel quantisation needs at least 2 dimensions, "
            f"got shape {weights.shape}"
        )
    # Largest absolute value of every channel: reduce all axes
    # except the last one.
    axes = tuple(range(weights.ndim - 1))
    channel_max = np.abs(weights).max(axis=axes)
    scales = channel_max / INT8_MAX
    scales = np.where(scales > 0, scales, 1.0)
    quantised = np.round(weights / scales)
    quantised = np.clip(quantised, -INT8_MAX, INT8_MAX).astype(np.int8)
    return quantised, scales.astype(np.float32)


def dequantise_per_channel(
    quantised: np.ndarray, scales: np.ndarray
) -> np.ndarray:
    """Turn int8 values back into floats: value * scale of its channel."""
    return (quantised.astype(np.float64) * scales).astype(np.float32)


def quantise_per_tensor(
    values: np.ndarray,
) -> tuple[np.ndarray, np.float32]:
    """Quantise a whole array with a single scale (used for biases)."""
    values = np.asarray(values, dtype=np.float64)
    largest = np.abs(values).max() if values.size else 0.0
    scale = largest / INT8_MAX if largest > 0 else 1.0
    quantised = np.clip(
        np.round(values / scale), -INT8_MAX, INT8_MAX
    ).astype(np.int8)
    return quantised, np.float32(scale)


def quantise_model_params(
    params: dict[str, np.ndarray],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Quantise every parameter tensor of a model.

    Weights (names ending in ``_w``) get one scale per output
    channel, biases (``_b``) one scale for the whole vector.
    Returns {name: (int8 values, scales)}.
    """
    quantised_params = {}
    for name, values in params.items():
        if name.endswith("_w"):
            quantised_params[name] = quantise_per_channel(values)
        else:
            quantised, scale = quantise_per_tensor(values)
            quantised_params[name] = (quantised, np.array([scale]))
    return quantised_params


def dequantise_model_params(
    quantised_params: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Rebuild float parameters from the quantised form."""
    return {
        name: dequantise_per_channel(quantised, scales)
        for name, (quantised, scales) in quantised_params.items()
    }


def quantised_size_kb(
    quantised_params: dict[str, tuple[np.ndarray, np.ndarray]],
) -> float:
    """Storage of the quantised model in kilobytes.

    One byte per int8 parameter, plus 4 bytes for every float32
    scale. The scales are few (one per channel), so the total is
    close to a quarter of the float32 size, but not exactly.
    """
    parameter_bytes = sum(q.size for q, _ in quantised_params.values())
    scale_bytes = sum(scales.size * 4 for _, scales in quantised_params.values())
    return (parameter_bytes + scale_bytes) / 1024


def float32_size_kb(params: dict[str, np.ndarray]) -> float:
    """Storage of the parameters as float32 numbers, in kilobytes."""
    return sum(values.size for values in params.values()) * 4 / 1024


def quantised_copy(model: SmallCNN) -> tuple[SmallCNN, float]:
    """A copy of the model with quantised-then-dequantised weights.

    The original model is not changed. Returns the copy and the
    quantised storage size in KB.
    """
    quantised_params = quantise_model_params(model.params)
    copied = copy.deepcopy(model)
    copied.params = dequantise_model_params(quantised_params)
    return copied, quantised_size_kb(quantised_params)


def describe_quantisation(
    name: str,
    model: SmallCNN,
    test_inputs: np.ndarray,
    test_labels: np.ndarray,
) -> dict:
    """One comparison row: float32 vs. int8 size and test accuracy."""
    quantised_model, int8_kb = quantised_copy(model)
    return {
        "name": name,
        "parameters": model.parameter_count(),
        "float32_kb": float32_size_kb(model.params),
        "int8_kb": int8_kb,
        "float32_accuracy": accuracy(model, test_inputs, test_labels),
        "int8_accuracy": accuracy(
            quantised_model, test_inputs, test_labels
        ),
    }


def plot_quantisation(rows: list[dict], output_path: Path) -> Path:
    """Bar chart: size and test accuracy, float32 vs. int8."""
    names = [row["name"] for row in rows]
    positions = np.arange(len(rows))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    float32_kb = [row["float32_kb"] for row in rows]
    int8_kb = [row["int8_kb"] for row in rows]
    axes[0].bar(
        positions - width / 2, float32_kb, width,
        label="float32", color="#4C72B0",
    )
    axes[0].bar(
        positions + width / 2, int8_kb, width,
        label="int8", color="#DD8452",
    )
    axes[0].set_xticks(positions, names)
    axes[0].set_title("Model size [KB]")
    for index, (big, small) in enumerate(zip(float32_kb, int8_kb)):
        axes[0].text(index - width / 2, big, f"{big:.0f} KB",
                     ha="center", va="bottom")
        axes[0].text(index + width / 2, small, f"{small:.0f} KB",
                     ha="center", va="bottom")
    axes[0].set_ylim(0, max(float32_kb) * 1.18)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    float32_acc = [100 * row["float32_accuracy"] for row in rows]
    int8_acc = [100 * row["int8_accuracy"] for row in rows]
    axes[1].bar(
        positions - width / 2, float32_acc, width,
        label="float32", color="#4C72B0",
    )
    axes[1].bar(
        positions + width / 2, int8_acc, width,
        label="int8", color="#DD8452",
    )
    axes[1].set_xticks(positions, names)
    axes[1].set_title("Test accuracy [%]")
    axes[1].set_ylim(0, 100)
    for index, (big, small) in enumerate(zip(float32_acc, int8_acc)):
        axes[1].text(index - width / 2, big, f"{big:.2f} %",
                     ha="center", va="bottom", fontsize=9)
        axes[1].text(index + width / 2, small, f"{small:.2f} %",
                     ha="center", va="bottom", fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(loc="lower left")

    fig.suptitle("Int8 quantisation: size vs. test accuracy", fontsize=13)
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Int8 quantisation of both models (step 7)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--small-model-path", type=Path, default=SMALL_MODEL_PATH
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    args = parser.parse_args()

    cache_path = args.data_dir.parent / "mfcc_cache.npz"
    data = load_or_compute_features(args.data_dir, cache_path)
    test_features, test_labels = data["test"]

    rows = []
    for name, path in (
        ("first model", args.model_path),
        ("small model", args.small_model_path),
    ):
        model, mean, std = load_model(path)
        test_inputs = standardise(test_features, mean, std)
        rows.append(
            describe_quantisation(name, model, test_inputs, test_labels)
        )

    print(
        f"{'model':<14} {'parameters':>12} {'float32 KB':>11} "
        f"{'int8 KB':>9} {'float32 test':>13} {'int8 test':>10}"
    )
    for row in rows:
        print(
            f"{row['name']:<14} {row['parameters']:>12,} "
            f"{row['float32_kb']:>11.1f} {row['int8_kb']:>9.1f} "
            f"{row['float32_accuracy']:>13.4f} "
            f"{row['int8_accuracy']:>10.4f}"
        )

    picture = plot_quantisation(
        rows, args.output_dir / "quantization.png"
    )
    print(f"Wrote {picture}")


if __name__ == "__main__":
    main()
