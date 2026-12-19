"""Train a smaller CNN and compare it with the first model (step 6).

The first model (step 4) has 152,966 parameters. On a
microcontroller, memory is small, so this step asks a simple
question: what happens if every layer is half as wide?

    first model:  16 / 32 convolution filters, 64 dense units
    small model:   8 / 16 convolution filters, 32 dense units

Everything else stays exactly the same -- same data, same MFCCs,
same standardisation, same training settings and seed -- so the
comparison is fair. The small model is trained with the same
``train_model`` function, only the three size options differ.

Reported for both models: parameter count, storage size as
float32 numbers (4 bytes each, the size before any int8
quantisation in a later step), validation accuracy and test
accuracy. The architecture was fixed before training; the test
numbers are reported, not used to search for settings.

Dataset: Google Speech Commands v0.02, CC BY 4.0 (see README.md).
Only numpy and matplotlib are used (BSD / PSF-style licences).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no display needed
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import DEFAULT_DATA_DIR
from src.train import (
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    EPOCHS,
    SOURCE_NOTE,
    SmallCNN,
    accuracy,
    load_model,
    load_or_compute_features,
    save_model,
    standardisation_values,
    standardise,
    train_model,
)

SMALL_MODEL_PATH = Path("models") / "tinyvoice_cnn_small.npz"

# Half the width of the first model in every layer.
SMALL_SIZES = {"conv1_filters": 8, "conv2_filters": 16, "dense_units": 32}
FIRST_SIZES = {"conv1_filters": 16, "conv2_filters": 32, "dense_units": 64}


def model_size_kb(parameter_count: int) -> float:
    """Storage for the parameters as float32 numbers, in kilobytes.

    Each parameter is one 32-bit float = 4 bytes. This is the size
    before int8 quantisation (a later step), which would store one
    byte per parameter instead.
    """
    return parameter_count * 4 / 1024


def describe_model(
    name: str,
    model: SmallCNN,
    validation_accuracy: float,
    test_accuracy: float,
) -> dict:
    """One comparison row: size and accuracy of a single model."""
    parameters = model.parameter_count()
    return {
        "name": name,
        "parameters": parameters,
        "size_kb": model_size_kb(parameters),
        "validation_accuracy": validation_accuracy,
        "test_accuracy": test_accuracy,
    }


def plot_comparison(rows: list[dict], output_path: Path) -> Path:
    """Bar chart: parameters, size and accuracy, first vs. small."""
    names = [row["name"] for row in rows]
    colours = ["#4C72B0", "#DD8452"][: len(rows)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))

    panels = [
        ("parameters", "Parameters", "{:,.0f}"),
        ("size_kb", "Size as float32 [KB]", "{:.0f} KB"),
    ]
    for axis, (key, title, label_format) in zip(axes[:2], panels):
        values = [row[key] for row in rows]
        axis.bar(names, values, color=colours)
        axis.set_title(title)
        for index, value in enumerate(values):
            axis.text(
                index, value, label_format.format(value),
                ha="center", va="bottom",
            )
        axis.set_ylim(0, max(values) * 1.18)
        axis.grid(axis="y", alpha=0.3)

    # Accuracy panel: validation and test side by side per model.
    positions = np.arange(len(rows))
    width = 0.36
    validation = [100 * row["validation_accuracy"] for row in rows]
    test = [100 * row["test_accuracy"] for row in rows]
    axes[2].bar(
        positions - width / 2, validation, width,
        label="validation", color="#4C72B0",
    )
    axes[2].bar(
        positions + width / 2, test, width,
        label="test", color="#DD8452",
    )
    axes[2].set_xticks(positions, names)
    axes[2].set_ylabel("accuracy [%]")
    axes[2].set_title("Accuracy")
    axes[2].set_ylim(0, 118)
    axes[2].legend(loc="upper center", ncol=2, framealpha=0.95)
    axes[2].grid(axis="y", alpha=0.3)
    for position, value in list(zip(positions - width / 2, validation)) + list(
        zip(positions + width / 2, test)
    ):
        axes[2].text(
            position, value, f"{value:.1f} %",
            ha="center", va="bottom", fontsize=9,
        )

    fig.suptitle("First model vs. smaller model (half the layer width)")
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the smaller CNN variant and compare it "
        "with the first model (step 6)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--first-model-path", type=Path, default=DEFAULT_MODEL_PATH
    )
    parser.add_argument(
        "--small-model-path", type=Path, default=SMALL_MODEL_PATH
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    args = parser.parse_args()

    cache_path = args.data_dir.parent / "mfcc_cache.npz"
    data = load_or_compute_features(args.data_dir, cache_path)
    mean, std = standardisation_values(data["train"][0])
    inputs = {
        split: standardise(features, mean, std)
        for split, (features, _) in data.items()
    }
    labels = {split: values[1] for split, values in data.items()}

    # First model: only evaluated here, it was trained in step 4.
    first_model, first_mean, first_std = load_model(args.first_model_path)
    first_inputs = {
        split: standardise(features, first_mean, first_std)
        for split, (features, _) in data.items()
    }
    first_row = describe_model(
        "first model",
        first_model,
        accuracy(first_model, first_inputs["validation"], labels["validation"]),
        accuracy(first_model, first_inputs["test"], labels["test"]),
    )

    # Small model: same training, only the layer sizes differ.
    small_model, history = train_model(
        inputs["train"],
        labels["train"],
        inputs["validation"],
        labels["validation"],
        epochs=args.epochs,
        **SMALL_SIZES,
    )
    saved = save_model(small_model, mean, std, args.small_model_path)
    print(f"Wrote small model to {saved}")
    small_row = describe_model(
        "small model",
        small_model,
        max(history["validation_accuracy"]),
        accuracy(small_model, inputs["test"], labels["test"]),
    )

    rows = [first_row, small_row]
    print(
        f"{'model':<14} {'parameters':>12} {'size KB':>9} "
        f"{'validation':>11} {'test':>8}"
    )
    for row in rows:
        print(
            f"{row['name']:<14} {row['parameters']:>12,} "
            f"{row['size_kb']:>9.1f} "
            f"{row['validation_accuracy']:>11.4f} "
            f"{row['test_accuracy']:>8.4f}"
        )

    picture = plot_comparison(rows, args.output_dir / "model_size.png")
    print(f"Wrote {picture}")


if __name__ == "__main__":
    main()
