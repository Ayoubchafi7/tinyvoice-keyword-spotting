"""Tests for the demo in src/demo.py.

No dataset and no trained model are needed: the tests write small
synthetic .wav files and save an untrained model with the same
``save_model`` the training uses. An untrained model cannot know
the right word, so the tests check the mechanics instead -- shape,
probabilities that sum to 1, padding/cropping notes and clear error
messages -- not recognition quality.
"""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.dataset import COMMANDS
from src.demo import classify_file, classify_samples, format_result, main
from src.features import SAMPLE_RATE
from src.train import SmallCNN, save_model


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write float samples (-1..1) as a mono 16-bit .wav file."""
    pcm = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return path


def tone(seconds: float = 1.0, frequency: float = 440.0) -> np.ndarray:
    """A simple sine tone, loud enough to look like a real clip."""
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return 0.5 * np.sin(2 * np.pi * frequency * time)


class DemoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        # Untrained model plus neutral standardisation, saved exactly
        # like src/train.py saves the real one.
        self.model_path = self.folder / "model.npz"
        save_model(
            SmallCNN(seed=1),
            mean=np.zeros(13, dtype=np.float32),
            std=np.ones(13, dtype=np.float32),
            path=self.model_path,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_probabilities_cover_all_commands_and_sum_to_one(self) -> None:
        wav = write_wav(self.folder / "tone.wav", tone())
        probabilities, notes = classify_file(wav, self.model_path)
        self.assertEqual(probabilities.shape, (len(COMMANDS),))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)
        self.assertTrue(np.all(probabilities >= 0))
        self.assertEqual(notes, [])

    def test_short_clip_is_padded_and_noted(self) -> None:
        wav = write_wav(self.folder / "short.wav", tone(seconds=0.5))
        probabilities, notes = classify_file(wav, self.model_path)
        self.assertEqual(probabilities.shape, (len(COMMANDS),))
        self.assertEqual(len(notes), 1)
        self.assertIn("padded with silence", notes[0])

    def test_long_clip_is_cropped_and_noted(self) -> None:
        wav = write_wav(self.folder / "long.wav", tone(seconds=2.0))
        _, notes = classify_file(wav, self.model_path)
        self.assertEqual(len(notes), 1)
        self.assertIn("cropped in the middle", notes[0])

    def test_silent_clip_is_noted(self) -> None:
        wav = write_wav(self.folder / "silent.wav", np.zeros(SAMPLE_RATE))
        probabilities, notes = classify_file(wav, self.model_path)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)
        self.assertIn("completely silent", notes[0])

    def test_missing_model_explains_how_to_train(self) -> None:
        wav = write_wav(self.folder / "tone.wav", tone())
        with self.assertRaises(FileNotFoundError) as caught:
            classify_file(wav, self.folder / "no_model.npz")
        self.assertIn("python3 -m src.train", str(caught.exception))

    def test_missing_wav_file_is_a_clear_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            classify_file(self.folder / "nope.wav", self.model_path)

    def test_wrong_sample_rate_is_rejected(self) -> None:
        wav = write_wav(
            self.folder / "slow.wav", tone(), sample_rate=SAMPLE_RATE // 2
        )
        with self.assertRaises(ValueError) as caught:
            classify_file(wav, self.model_path)
        self.assertIn("16000 Hz", str(caught.exception))

    def test_classify_samples_matches_file_result(self) -> None:
        samples = tone()
        wav = write_wav(self.folder / "tone.wav", samples)
        from_file, _ = classify_file(wav, self.model_path)
        model = SmallCNN(seed=1)
        direct = classify_samples(
            samples,
            model,
            mean=np.zeros(13, dtype=np.float32),
            std=np.ones(13, dtype=np.float32),
        )
        # The .wav round trip quantises to 16 bit, so the values are
        # close but not bit-identical.
        np.testing.assert_allclose(from_file, direct, atol=0.01)

    def test_format_result_puts_best_command_first(self) -> None:
        probabilities = np.array([0.05, 0.05, 0.05, 0.05, 0.75, 0.05])
        text = format_result(Path("clip.wav"), probabilities, [])
        best = COMMANDS[int(probabilities.argmax())]
        self.assertIn(f'Predicted command: "{best}" (75.0 % confident)', text)
        probability_lines = text.splitlines()[-len(COMMANDS):]
        self.assertIn(best, probability_lines[0])

    def test_main_returns_zero_and_prints_prediction(self) -> None:
        wav = write_wav(self.folder / "tone.wav", tone())
        self.assertEqual(
            main([str(wav), "--model-path", str(self.model_path)]), 0
        )

    def test_main_returns_one_for_missing_model(self) -> None:
        wav = write_wav(self.folder / "tone.wav", tone())
        self.assertEqual(
            main([str(wav), "--model-path", str(self.folder / "x.npz")]), 1
        )


if __name__ == "__main__":
    unittest.main()
