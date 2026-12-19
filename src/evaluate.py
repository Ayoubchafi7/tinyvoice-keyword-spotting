"""Analyse the errors of the trained model (step 5).

One accuracy number (90.25 % on the test set) does not say *where*
the model fails. This module loads the trained model from step 4,
runs it on the test clips and builds a confusion matrix: rows are
the true command, columns are what the model predicted. The
diagonal is correct; every other cell is a specific confusion, for
example true "go" predicted as "down".

From the matrix we get three honest views:

- accuracy per command (which words are easy, which are hard),
- the most common confusions (which pairs get mixed up),
- the overall accuracy, as a check against step 4.

Nothing is trained or changed here; the model file is only read.
The test set is used for reporting, not for choosing settings.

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

from src.dataset import COMMANDS, DEFAULT_DATA_DIR
from src.train import (
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    SOURCE_NOTE,
    confusion_matrix,
    load_model,
    load_or_compute_features,
    standardise,
)


def per_class_accuracy(matrix: np.ndarray) -> np.ndarray:
    """Correct fraction for each true command (diagonal / row sum).

    A command with no test clips gets 0.0 instead of a division by
    zero, so the function is safe on small synthetic tables too.
    """
    row_totals = matrix.sum(axis=1)
    correct = np.diag(matrix).astype(np.float64)
    return np.divide(
        correct, row_totals, out=np.zeros_like(correct), where=row_totals > 0
    )


def top_confusions(
    matrix: np.ndarray, commands: list[str] = COMMANDS, limit: int = 5
) -> list[tuple[str, str, int]]:
    """The largest off-diagonal cells, biggest first.

    Returns (true command, predicted command, clip count) triples.
    Ties are ordered by command order so the result is stable.
    """
    confusions = []
    for true_index, true_command in enumerate(commands):
        for predicted_index, predicted_command in enumerate(commands):
            if true_index == predicted_index:
                continue  # the diagonal is correct, not a confusion
            count = int(matrix[true_index, predicted_index])
            if count > 0:
                confusions.append((true_command, predicted_command, count))
    confusions.sort(key=lambda item: -item[2])
    return confusions[:limit]


def evaluate_predictions(
    labels: np.ndarray, predictions: np.ndarray
) -> dict:
    """All step-5 numbers for one set of predictions."""
    matrix = confusion_matrix(labels, predictions, len(COMMANDS))
    return {
        "matrix": matrix,
        "accuracy": float((predictions == labels).mean()),
        "correct": int((predictions == labels).sum()),
        "total": int(len(labels)),
        "per_class_accuracy": per_class_accuracy(matrix),
        "top_confusions": top_confusions(matrix),
    }


def plot_confusion_matrix(
    matrix: np.ndarray, accuracy: float, output_path: Path
) -> Path:
    """Draw the confusion matrix with counts and row percentages.

    Colour shows the share of the row (true command), so a row with
    many clips does not look "more wrong" than a small row. Each
    cell shows the clip count and its percentage of the row.
    """
    row_totals = matrix.sum(axis=1, keepdims=True)
    row_share = np.divide(
        matrix, row_totals, out=np.zeros(matrix.shape, dtype=float),
        where=row_totals > 0,
    )

    fig, axis = plt.subplots(figsize=(7.5, 6.5))
    image = axis.imshow(row_share, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(COMMANDS)), COMMANDS, rotation=45)
    axis.set_yticks(range(len(COMMANDS)), COMMANDS)
    axis.set_xlabel("predicted command")
    axis.set_ylabel("true command")
    axis.set_title(
        "Confusion matrix on the test set\n"
        f"overall accuracy {100 * accuracy:.2f} %"
    )
    for row in range(len(COMMANDS)):
        for col in range(len(COMMANDS)):
            colour = "white" if row_share[row, col] > 0.5 else "black"
            axis.text(
                col, row,
                f"{matrix[row, col]}\n{100 * row_share[row, col]:.1f} %",
                ha="center", va="center", fontsize=9, color=colour,
            )
    fig.colorbar(image, ax=axis, shrink=0.85, label="share of true command")
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Confusion matrix analysis of the trained model "
        "on the test set (step 5)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    args = parser.parse_args()

    model, mean, std = load_model(args.model_path)
    cache_path = args.data_dir.parent / "mfcc_cache.npz"
    data = load_or_compute_features(args.data_dir, cache_path)
    test_features, test_labels = data["test"]
    predictions = model.predict(standardise(test_features, mean, std))
    result = evaluate_predictions(test_labels, predictions)

    print(
        f"Test accuracy: {result['accuracy']:.4f} "
        f"({result['correct']}/{result['total']} clips)"
    )
    print("Accuracy per command:")
    matrix = result["matrix"]
    for index, command in enumerate(COMMANDS):
        print(
            f"  {command:<6} {result['per_class_accuracy'][index]:.4f} "
            f"({matrix[index, index]}/{matrix[index].sum()})"
        )
    print("Most common confusions (true -> predicted):")
    for true_command, predicted_command, count in result["top_confusions"]:
        print(f"  {true_command} -> {predicted_command}: {count} clips")

    picture = plot_confusion_matrix(
        matrix, result["accuracy"], args.output_dir / "confusion_matrix.png"
    )
    print(f"Wrote {picture}")


if __name__ == "__main__":
    main()
