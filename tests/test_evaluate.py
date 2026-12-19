"""Tests for src/evaluate.py and the smaller model (steps 5 and 6).

Small synthetic label/prediction lists with known answers are used,
so the tests need neither the dataset nor a trained model.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dataset import COMMANDS
from src.evaluate import (
    evaluate_predictions,
    per_class_accuracy,
    plot_confusion_matrix,
    top_confusions,
)
from src.shrink_model import (
    FIRST_SIZES,
    SMALL_SIZES,
    describe_model,
    model_size_kb,
    plot_comparison,
)
from src.train import SmallCNN, confusion_matrix, load_model, save_model


class EvaluateTest(unittest.TestCase):
    def test_per_class_accuracy(self) -> None:
        matrix = np.array([[8, 2], [1, 9]])
        np.testing.assert_allclose(per_class_accuracy(matrix), [0.8, 0.9])

    def test_per_class_accuracy_empty_row_is_zero(self) -> None:
        matrix = np.array([[0, 0], [1, 9]])
        np.testing.assert_allclose(per_class_accuracy(matrix), [0.0, 0.9])

    def test_top_confusions_sorted_and_diagonal_ignored(self) -> None:
        labels = np.array([0, 0, 0, 1, 1, 5, 5, 5])
        predictions = np.array([0, 1, 1, 1, 0, 3, 3, 5])
        matrix = confusion_matrix(labels, predictions, len(COMMANDS))
        confusions = top_confusions(matrix, limit=3)
        # Two confusions happen twice; ties keep command order.
        self.assertEqual(confusions[0], ("on", "off", 2))
        self.assertEqual(confusions[1], ("go", "down", 2))
        self.assertTrue(all(true != pred for true, pred, _ in confusions))

    def test_evaluate_predictions_counts(self) -> None:
        labels = np.array([0, 1, 2, 3])
        predictions = np.array([0, 1, 3, 3])
        result = evaluate_predictions(labels, predictions)
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["total"], 4)
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertEqual(result["matrix"].sum(), 4)

    def test_plot_confusion_matrix_creates_png(self) -> None:
        matrix = confusion_matrix(
            np.array([0, 1, 5]), np.array([0, 2, 3]), len(COMMANDS)
        )
        with tempfile.TemporaryDirectory() as folder:
            path = plot_confusion_matrix(
                matrix, 1 / 3, Path(folder) / "confusion_matrix.png"
            )
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)


class ShrinkModelTest(unittest.TestCase):
    def test_small_model_has_far_fewer_parameters(self) -> None:
        first = SmallCNN(**FIRST_SIZES)
        small = SmallCNN(**SMALL_SIZES)
        self.assertEqual(first.parameter_count(), 152966)
        self.assertEqual(small.parameter_count(), 38470)
        self.assertLess(small.parameter_count(), first.parameter_count() / 3)

    def test_small_model_forward_shape(self) -> None:
        small = SmallCNN(**SMALL_SIZES)
        inputs = np.zeros((2, 98, 13, 1), dtype=np.float32)
        probabilities = small.forward(inputs)
        self.assertEqual(probabilities.shape, (2, len(COMMANDS)))
        np.testing.assert_allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-5
        )

    def test_model_size_kb_counts_four_bytes_per_parameter(self) -> None:
        self.assertAlmostEqual(model_size_kb(1024), 4.0)
        self.assertAlmostEqual(model_size_kb(0), 0.0)

    def test_describe_model_row(self) -> None:
        row = describe_model("small model", SmallCNN(**SMALL_SIZES), 0.9, 0.88)
        self.assertEqual(row["parameters"], 38470)
        self.assertAlmostEqual(row["size_kb"], 38470 * 4 / 1024)
        self.assertEqual(row["test_accuracy"], 0.88)

    def test_small_model_save_and_load_keeps_sizes(self) -> None:
        small = SmallCNN(**SMALL_SIZES, seed=3)
        inputs = np.random.default_rng(0).normal(
            size=(3, 98, 13, 1)
        ).astype(np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = save_model(
                small, np.zeros(13), np.ones(13), Path(folder) / "small.npz"
            )
            loaded, _, _ = load_model(path)
        self.assertEqual(loaded.parameter_count(), small.parameter_count())
        np.testing.assert_array_equal(
            loaded.predict(inputs), small.predict(inputs)
        )

    def test_plot_comparison_creates_png(self) -> None:
        rows = [
            describe_model("first model", SmallCNN(**FIRST_SIZES), 0.92, 0.90),
            describe_model("small model", SmallCNN(**SMALL_SIZES), 0.90, 0.88),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = plot_comparison(rows, Path(folder) / "model_size.png")
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
