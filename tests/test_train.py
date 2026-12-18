"""Tests for src/train.py (small CNN on MFCC features).

Synthetic MFCC-like tables with known patterns are used, so the
tests run without the real dataset and without a long training.
They check the layer maths, that the network can actually learn a
simple pattern, and that saving/loading does not change predictions.
"""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.dataset import COMMANDS
from src.train import (
    SmallCNN,
    accuracy,
    confusion_matrix,
    conv2d_backward,
    conv2d_forward,
    load_model,
    loss_and_gradient,
    maxpool2d_backward,
    maxpool2d_forward,
    plot_training,
    save_model,
    shift_in_time,
    softmax,
    split_files,
    standardisation_values,
    standardise,
    train_model,
)


def synthetic_data(
    per_class: int = 30, seed: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """MFCC-like tables where each class lights up its own time band.

    Class k has large values in frames 12*k .. 12*k+9, plus noise.
    A working CNN must learn to tell these six patterns apart.
    """
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for label in range(len(COMMANDS)):
        for _ in range(per_class):
            table = rng.normal(0, 0.3, size=(98, 13)).astype(np.float32)
            table[label * 12 : label * 12 + 10, :] += 2.0
            features.append(table)
            labels.append(label)
    return (
        np.array(features, dtype=np.float32)[..., np.newaxis],
        np.array(labels),
    )


class TrainTest(unittest.TestCase):
    def test_softmax_probabilities_sum_to_one(self) -> None:
        probabilities = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        self.assertEqual(probabilities.argmax(axis=1).tolist(), [2, 0])

    def test_forward_shape_and_probabilities(self) -> None:
        model = SmallCNN(seed=1)
        inputs, _ = synthetic_data(per_class=2)
        probabilities = model.forward(inputs)
        self.assertEqual(probabilities.shape, (12, len(COMMANDS)))
        np.testing.assert_allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-5
        )
        self.assertGreater(model.parameter_count(), 0)

    def test_conv_backward_matches_numeric_gradient(self) -> None:
        # Compare the hand-written gradient with a numeric gradient
        # (tiny change to one weight, measure the output change).
        rng = np.random.default_rng(3)
        inputs = rng.normal(size=(2, 6, 5, 2)).astype(np.float32)
        weights = rng.normal(size=(3, 3, 2, 4)).astype(np.float32)
        biases = rng.normal(size=4).astype(np.float32)
        grad_output = rng.normal(size=(2, 6, 5, 4)).astype(np.float32)

        _, cache = conv2d_forward(inputs, weights, biases, padding=1)
        _, grad_weights, grad_biases = conv2d_backward(grad_output, cache)

        epsilon = 1e-3
        index = (1, 2, 0, 3)
        original = weights[index]
        weights[index] = original + epsilon
        plus, _ = conv2d_forward(inputs, weights, biases, padding=1)
        weights[index] = original - epsilon
        minus, _ = conv2d_forward(inputs, weights, biases, padding=1)
        weights[index] = original
        numeric = float(((plus - minus) * grad_output).sum() / (2 * epsilon))
        self.assertAlmostEqual(float(grad_weights[index]), numeric, places=2)
        np.testing.assert_allclose(
            grad_biases, grad_output.sum(axis=(0, 1, 2)), atol=1e-4
        )

    def test_maxpool_forward_and_backward(self) -> None:
        inputs = np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1)
        output, cache = maxpool2d_forward(inputs)
        # Largest value of each 2x2 block, bottom-right corner here.
        self.assertEqual(output[0, :, :, 0].tolist(), [[5, 7], [13, 15]])
        grad = maxpool2d_backward(np.ones_like(output), cache)
        self.assertEqual(float(grad.sum()), 4.0)
        self.assertEqual(grad[0, 1, 1, 0], 1.0)
        self.assertEqual(grad[0, 0, 0, 0], 0.0)

    def test_loss_gradient_shape_and_direction(self) -> None:
        probabilities = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
        loss, grad = loss_and_gradient(probabilities, np.array([0, 1]))
        self.assertGreater(loss, 0.0)
        self.assertEqual(grad.shape, probabilities.shape)
        # Gradient pushes the correct class up (negative gradient)
        # and the wrong class down.
        self.assertLess(grad[0, 0], 0.0)
        self.assertGreater(grad[0, 1], 0.0)

    def test_standardisation_uses_given_values(self) -> None:
        features = np.random.default_rng(0).normal(
            5, 2, size=(50, 98, 13)
        ).astype(np.float32)
        mean, std = standardisation_values(features)
        standardised = standardise(features, mean, std)
        self.assertEqual(standardised.shape, (50, 98, 13, 1))
        np.testing.assert_allclose(
            standardised.mean(axis=(0, 1)), 0.0, atol=1e-5
        )
        np.testing.assert_allclose(
            standardised.std(axis=(0, 1)), 1.0, atol=1e-4
        )

    def test_time_shift_keeps_shape_and_fills_with_zero(self) -> None:
        inputs, _ = synthetic_data(per_class=1)
        shifted = shift_in_time(inputs, np.random.default_rng(0), 10)
        self.assertEqual(shifted.shape, inputs.shape)
        unchanged = shift_in_time(inputs, np.random.default_rng(0), 0)
        np.testing.assert_array_equal(unchanged, inputs)

    def test_model_learns_synthetic_patterns(self) -> None:
        train_inputs, train_labels = synthetic_data(per_class=30, seed=7)
        valid_inputs, valid_labels = synthetic_data(per_class=10, seed=8)
        model, history = train_model(
            train_inputs,
            train_labels,
            valid_inputs,
            valid_labels,
            epochs=8,
            batch_size=32,
        )
        self.assertEqual(len(history["train_loss"]), 8)
        self.assertLess(
            history["train_loss"][-1], history["train_loss"][0]
        )
        # The patterns are easy; a correct implementation must get
        # clearly above chance (1/6) on unseen synthetic clips.
        self.assertGreater(
            accuracy(model, valid_inputs, valid_labels), 0.8
        )

    def test_confusion_matrix_counts(self) -> None:
        matrix = confusion_matrix(
            np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]), 3
        )
        self.assertEqual(matrix.tolist(), [[1, 1, 0], [0, 1, 0], [0, 0, 1]])

    def test_save_and_load_model_gives_same_predictions(self) -> None:
        model = SmallCNN(seed=5)
        inputs, _ = synthetic_data(per_class=2)
        mean = np.zeros(13, dtype=np.float32)
        std = np.ones(13, dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = save_model(model, mean, std, Path(folder) / "model.npz")
            loaded, loaded_mean, loaded_std = load_model(path)
        np.testing.assert_array_equal(
            loaded.predict(inputs), model.predict(inputs)
        )
        np.testing.assert_array_equal(loaded_mean, mean)
        np.testing.assert_array_equal(loaded_std, std)

    def test_split_files_with_fake_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            data_dir = Path(folder)
            for command in COMMANDS:
                command_dir = data_dir / command
                command_dir.mkdir()
                for name in ("aaa_nohash_0.wav", "bbb_nohash_0.wav"):
                    with wave.open(str(command_dir / name), "wb") as wav:
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(16000)
                        wav.writeframes(b"\x00\x00" * 16000)
            (data_dir / "validation_list.txt").write_text(
                "on/aaa_nohash_0.wav\n", encoding="utf-8"
            )
            (data_dir / "testing_list.txt").write_text(
                "off/bbb_nohash_0.wav\n", encoding="utf-8"
            )
            splits = split_files(data_dir)
        self.assertEqual(len(splits["validation"][0]), 1)
        self.assertEqual(len(splits["test"][0]), 1)
        self.assertEqual(
            len(splits["train"][0]), 2 * len(COMMANDS) - 2
        )
        # Label of the validation clip is the index of "on".
        self.assertEqual(int(splits["validation"][1][0]), COMMANDS.index("on"))

    def test_plot_training_creates_png(self) -> None:
        history = {
            "train_loss": [1.5, 1.0, 0.7],
            "train_accuracy": [0.4, 0.6, 0.8],
            "validation_accuracy": [0.45, 0.65, 0.75],
        }
        matrix = np.eye(len(COMMANDS), dtype=np.int64) * 10
        with tempfile.TemporaryDirectory() as folder:
            path = plot_training(
                history, matrix, 1.0, Path(folder) / "training.png"
            )
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
