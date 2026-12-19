"""Tests for int8 quantisation (step 7) and the noise test (step 8).

Small synthetic arrays only: the real models and clips are checked
by running ``python3 -m src.quantize`` and
``python3 -m src.noise_test``.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.noise_test import (
    measured_snr_db,
    mix_noise_at_snr,
    plot_noise_robustness,
)
from src.quantize import (
    INT8_MAX,
    dequantise_model_params,
    dequantise_per_channel,
    float32_size_kb,
    plot_quantisation,
    quantise_model_params,
    quantise_per_channel,
    quantise_per_tensor,
    quantised_copy,
    quantised_size_kb,
)
from src.train import SmallCNN


class TestQuantisePerChannel(unittest.TestCase):
    def test_values_stay_in_int8_range(self):
        rng = np.random.default_rng(0)
        weights = rng.standard_normal((5, 5, 1, 4)).astype(np.float32)
        quantised, scales = quantise_per_channel(weights)
        self.assertEqual(quantised.dtype, np.int8)
        self.assertEqual(quantised.shape, weights.shape)
        self.assertEqual(scales.shape, (4,))
        self.assertLessEqual(int(np.abs(quantised).max()), INT8_MAX)

    def test_largest_value_of_each_channel_uses_full_range(self):
        weights = np.array([[1.0, 0.01], [-0.5, -0.02]], dtype=np.float32)
        quantised, _ = quantise_per_channel(weights)
        # Channel 0 maximum is 1.0, channel 1 maximum is 0.02; both
        # must reach (almost) the full int8 range. With one shared
        # scale the small channel would be crushed to 1 or 2 steps.
        self.assertEqual(int(np.abs(quantised[:, 0]).max()), INT8_MAX)
        self.assertEqual(int(np.abs(quantised[:, 1]).max()), INT8_MAX)

    def test_round_trip_is_close_but_not_exact(self):
        rng = np.random.default_rng(1)
        weights = rng.standard_normal((20, 8)).astype(np.float32)
        quantised, scales = quantise_per_channel(weights)
        rebuilt = dequantise_per_channel(quantised, scales)
        error = np.abs(rebuilt - weights)
        # Every weight moves by at most half a quantisation step.
        self.assertTrue(np.all(error <= scales / 2 + 1e-6))
        # And rounding really happens: not all values survive.
        self.assertTrue(np.any(error > 0))

    def test_zero_channel_stays_zero(self):
        weights = np.zeros((3, 2), dtype=np.float32)
        weights[:, 0] = [0.3, -0.6, 0.9]
        quantised, scales = quantise_per_channel(weights)
        rebuilt = dequantise_per_channel(quantised, scales)
        self.assertTrue(np.all(rebuilt[:, 1] == 0.0))
        self.assertTrue(np.all(np.isfinite(scales)))

    def test_zero_weight_stays_exactly_zero(self):
        weights = np.array([[0.0, 2.0], [1.0, -2.0]], dtype=np.float32)
        quantised, scales = quantise_per_channel(weights)
        rebuilt = dequantise_per_channel(quantised, scales)
        self.assertEqual(float(rebuilt[0, 0]), 0.0)

    def test_one_dimensional_input_is_rejected(self):
        with self.assertRaises(ValueError):
            quantise_per_channel(np.zeros(4, dtype=np.float32))


class TestQuantiseModel(unittest.TestCase):
    def setUp(self):
        self.model = SmallCNN(
            conv1_filters=2, conv2_filters=3, dense_units=4, seed=3
        )

    def test_every_tensor_is_quantised(self):
        quantised = quantise_model_params(self.model.params)
        self.assertEqual(set(quantised), set(self.model.params))
        for name, (values, scales) in quantised.items():
            self.assertEqual(values.dtype, np.int8, name)
            self.assertEqual(
                values.shape, self.model.params[name].shape, name
            )
            if name.endswith("_w"):
                # One scale per output channel.
                self.assertEqual(
                    scales.shape, (self.model.params[name].shape[-1],), name
                )
            else:
                self.assertEqual(scales.shape, (1,), name)

    def test_dequantised_params_keep_shapes(self):
        rebuilt = dequantise_model_params(
            quantise_model_params(self.model.params)
        )
        for name, values in self.model.params.items():
            self.assertEqual(rebuilt[name].shape, values.shape, name)
            self.assertTrue(np.all(np.isfinite(rebuilt[name])), name)

    def test_int8_size_is_about_a_quarter(self):
        quantised = quantise_model_params(self.model.params)
        int8_kb = quantised_size_kb(quantised)
        float32_kb = float32_size_kb(self.model.params)
        self.assertLess(int8_kb, float32_kb)
        # 1 byte instead of 4, plus a few scale bytes.
        self.assertLess(int8_kb, float32_kb / 3)
        self.assertGreater(int8_kb, float32_kb / 5)

    def test_quantised_copy_does_not_change_original(self):
        before = {
            name: values.copy()
            for name, values in self.model.params.items()
        }
        copied, size_kb = quantised_copy(self.model)
        self.assertGreater(size_kb, 0)
        for name, values in self.model.params.items():
            self.assertTrue(np.array_equal(values, before[name]), name)
        # The copy still predicts valid class indices.
        inputs = np.zeros((2, 98, 13, 1), dtype=np.float32)
        predictions = copied.predict(inputs)
        self.assertEqual(predictions.shape, (2,))
        self.assertTrue(np.all((0 <= predictions) & (predictions < 6)))

    def test_per_tensor_quantisation(self):
        values = np.array([0.0, 0.5, -1.0], dtype=np.float32)
        quantised, scale = quantise_per_tensor(values)
        self.assertEqual(int(quantised[0]), 0)
        self.assertEqual(int(quantised[2]), -INT8_MAX)
        rebuilt = quantised.astype(np.float64) * float(scale)
        self.assertTrue(np.allclose(rebuilt, values, atol=float(scale)))

    def test_plot_is_written(self):
        rows = [
            {
                "name": "first model",
                "parameters": 152966,
                "float32_kb": 597.5,
                "int8_kb": 149.6,
                "float32_accuracy": 0.9025,
                "int8_accuracy": 0.90,
            },
            {
                "name": "small model",
                "parameters": 38470,
                "float32_kb": 150.3,
                "int8_kb": 37.7,
                "float32_accuracy": 0.8616,
                "int8_accuracy": 0.86,
            },
        ]
        with tempfile.TemporaryDirectory() as folder:
            picture = plot_quantisation(
                rows, Path(folder) / "quantization.png"
            )
            self.assertTrue(picture.is_file())
            self.assertGreater(picture.stat().st_size, 0)


class TestMixNoise(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.samples = 0.3 * rng.standard_normal(16000)
        self.noise = rng.standard_normal(16000)

    def test_measured_snr_matches_requested_snr(self):
        for snr_db in (20.0, 10.0, 5.0, 0.0, -5.0):
            noisy = mix_noise_at_snr(self.samples, self.noise, snr_db)
            self.assertAlmostEqual(
                measured_snr_db(self.samples, noisy), snr_db, places=6
            )

    def test_speech_itself_is_not_scaled(self):
        # At a very high SNR the noisy clip is almost the original.
        noisy = mix_noise_at_snr(self.samples, self.noise, 60.0)
        # Noise RMS is 0.3 / 1000 here; single noise peaks can be a
        # few times the RMS, hence the tolerance.
        self.assertTrue(np.allclose(noisy, self.samples, atol=2e-3))

    def test_silent_clip_is_returned_unchanged(self):
        silence = np.zeros(16000)
        noisy = mix_noise_at_snr(silence, self.noise, 0.0)
        self.assertTrue(np.array_equal(noisy, silence))

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            mix_noise_at_snr(self.samples, self.noise[:100], 10.0)

    def test_plot_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            picture = plot_noise_robustness(
                [None, 20.0, 10.0, 0.0],
                [0.9025, 0.89, 0.85, 0.60],
                Path(folder) / "noise_robustness.png",
            )
            self.assertTrue(picture.is_file())
            self.assertGreater(picture.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
