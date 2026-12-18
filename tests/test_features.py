"""Tests for src/features.py (MFCC extraction).

Synthetic signals with known properties are used: a sine tone, a
different tone, silence, and too short / too long clips. That checks
the shape and the behaviour of the features without the real
dataset. One test also draws the MFCC picture from a tiny fake
dataset, like the tests for src/visualize.py.
"""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.dataset import COMMANDS
from src.features import (
    CLIP_SAMPLES,
    FFT_SIZE,
    N_MELS,
    N_MFCC,
    SAMPLE_RATE,
    compute_mfcc,
    fix_length,
    frame_signal,
    hz_to_mel,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
    plot_mfccs,
    pre_emphasis,
)

# 25 ms frames (400 samples) every 10 ms (160 samples) over one
# second (16,000 samples): (16000 - 400) // 160 + 1 = 98 frames.
EXPECTED_FRAMES = 98


def sine_tone(frequency: float, amplitude: float = 0.5,
              samples: int = CLIP_SAMPLES) -> np.ndarray:
    """One sine tone as float samples between -1 and 1."""
    times = np.arange(samples) / SAMPLE_RATE
    return amplitude * np.sin(2 * np.pi * frequency * times)


class FeaturesTest(unittest.TestCase):
    def test_mfcc_shape_for_one_second(self) -> None:
        mfcc = compute_mfcc(sine_tone(1000.0))
        self.assertEqual(mfcc.shape, (EXPECTED_FRAMES, N_MFCC))
        self.assertTrue(np.all(np.isfinite(mfcc)))

    def test_short_clip_is_padded_long_clip_is_cropped(self) -> None:
        short = compute_mfcc(sine_tone(1000.0, samples=SAMPLE_RATE // 2))
        long = compute_mfcc(sine_tone(1000.0, samples=2 * SAMPLE_RATE))
        self.assertEqual(short.shape, (EXPECTED_FRAMES, N_MFCC))
        self.assertEqual(long.shape, (EXPECTED_FRAMES, N_MFCC))

    def test_fix_length(self) -> None:
        padded = fix_length(np.ones(4), target_length=6)
        self.assertEqual(padded.tolist(), [1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        cropped = fix_length(np.arange(8.0), target_length=4)
        # Cropped in the middle: two samples lost at each end.
        self.assertEqual(cropped.tolist(), [2.0, 3.0, 4.0, 5.0])

    def test_silence_stays_finite(self) -> None:
        # log(0) must not produce -inf or NaN for a silent clip.
        mfcc = compute_mfcc(np.zeros(CLIP_SAMPLES))
        self.assertEqual(mfcc.shape, (EXPECTED_FRAMES, N_MFCC))
        self.assertTrue(np.all(np.isfinite(mfcc)))

    def test_log_mel_dynamic_range_is_limited(self) -> None:
        # Half silence, half tone: silent frames must not fall more
        # than 80 dB (ln(1e8) in natural log) below the loudest point.
        samples = sine_tone(1000.0)
        samples[: SAMPLE_RATE // 2] = 0.0
        log_mel = log_mel_spectrogram(samples)
        self.assertLessEqual(log_mel.max() - log_mel.min(), np.log(1e8) + 1e-9)

    def test_loudness_is_normalised(self) -> None:
        # The same tone, quiet and loud, must give (almost) the same
        # features, because the peak is normalised to 1.
        quiet = compute_mfcc(sine_tone(1000.0, amplitude=0.05))
        loud = compute_mfcc(sine_tone(1000.0, amplitude=0.9))
        np.testing.assert_allclose(quiet, loud, atol=1e-6)

    def test_different_tones_give_different_features(self) -> None:
        low = compute_mfcc(sine_tone(300.0))
        high = compute_mfcc(sine_tone(3000.0))
        self.assertFalse(np.allclose(low, high))
        # And the difference must be clear, not just rounding noise.
        self.assertGreater(np.abs(low - high).mean(), 0.1)

    def test_pre_emphasis_formula(self) -> None:
        result = pre_emphasis(np.array([1.0, 1.0, 1.0]), coefficient=0.97)
        # First sample unchanged, then x[n] - 0.97 * x[n-1] = 0.03.
        np.testing.assert_allclose(result, [1.0, 0.03, 0.03])

    def test_frame_signal(self) -> None:
        frames = frame_signal(np.arange(10.0), frame_length=4, hop_length=3)
        self.assertEqual(frames.shape, (3, 4))
        self.assertEqual(frames[1].tolist(), [3.0, 4.0, 5.0, 6.0])
        with self.assertRaises(ValueError):
            frame_signal(np.arange(3.0), frame_length=4, hop_length=1)

    def test_mel_scale_round_trip(self) -> None:
        for frequency in (20.0, 1000.0, 8000.0):
            self.assertAlmostEqual(
                mel_to_hz(hz_to_mel(frequency)), frequency, places=6
            )

    def test_mel_filterbank_shape_and_peaks(self) -> None:
        filterbank = mel_filterbank()
        self.assertEqual(filterbank.shape, (N_MELS, FFT_SIZE // 2 + 1))
        self.assertTrue(np.all(filterbank >= 0.0))
        self.assertTrue(np.all(filterbank <= 1.0))
        # Every filter must actually catch some frequency, and the
        # peak of each filter must move to higher frequencies.
        peak_bins = filterbank.argmax(axis=1)
        self.assertTrue(np.all(filterbank.max(axis=1) > 0.5))
        self.assertTrue(np.all(np.diff(peak_bins) > 0))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_mfcc(sine_tone(1000.0), sample_rate=8000)
        with self.assertRaises(ValueError):
            compute_mfcc(np.array([]))
        with self.assertRaises(ValueError):
            compute_mfcc(np.full(CLIP_SAMPLES, np.nan))

    def test_plot_creates_png_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "speech_commands"
            for command in COMMANDS:
                folder = data_dir / command
                folder.mkdir(parents=True)
                pcm = (sine_tone(1000.0) * 32767).astype(np.int16)
                with wave.open(str(folder / "aaaa_nohash_0.wav"), "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(SAMPLE_RATE)
                    wav.writeframes(pcm.tobytes())
            picture = plot_mfccs(data_dir, Path(tmp) / "images" / "mfcc.png")
            self.assertTrue(picture.is_file())
            self.assertGreater(picture.stat().st_size, 10_000)
            # Every PNG file starts with the same 8 magic bytes.
            self.assertEqual(picture.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
