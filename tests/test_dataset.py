"""Tests for src/dataset.py using a tiny fake dataset.

The tests create a temporary folder that looks like the real dataset
(one folder per command, small .wav files, split lists), so they run
fast and do not need the real download.
"""

import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import (
    COMMANDS,
    count_samples,
    find_samples,
    read_split_list,
    split_counts,
    wav_info,
    which_set,
)


def write_wav(path: Path, frames: int = 16000, sample_rate: int = 16000) -> None:
    """Write a silent mono .wav file with the given length."""
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit samples
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frames)


class DatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)
        # Two clips per command, named like the real dataset files.
        for command in COMMANDS:
            folder = self.data_dir / command
            folder.mkdir()
            write_wav(folder / "aaaa_nohash_0.wav")
            write_wav(folder / "bbbb_nohash_1.wav")
        # One validation clip and one test clip, the rest is training.
        (self.data_dir / "validation_list.txt").write_text(
            "on/aaaa_nohash_0.wav\n", encoding="utf-8"
        )
        (self.data_dir / "testing_list.txt").write_text(
            "off/bbbb_nohash_1.wav\n", encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_find_and_count_samples(self) -> None:
        samples = find_samples(self.data_dir)
        self.assertEqual(list(samples), COMMANDS)
        self.assertEqual(count_samples(samples), {c: 2 for c in COMMANDS})

    def test_missing_folder_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            find_samples(self.data_dir / "does-not-exist")

    def test_read_split_list(self) -> None:
        self.assertEqual(
            read_split_list(self.data_dir, "validation_list.txt"),
            {"on/aaaa_nohash_0.wav"},
        )
        self.assertEqual(
            read_split_list(self.data_dir, "missing.txt"), set()
        )

    def test_split_counts(self) -> None:
        samples = find_samples(self.data_dir)
        splits = split_counts(self.data_dir, samples)
        self.assertEqual(splits["on"]["validation"], 1)
        self.assertEqual(splits["on"]["train"], 1)
        self.assertEqual(splits["off"]["test"], 1)
        self.assertEqual(splits["go"]["train"], 2)

    def test_which_set_groups_by_speaker(self) -> None:
        # All clips of one speaker must land in the same set.
        first = which_set("0a7c2a8d_nohash_0.wav")
        self.assertIn(first, {"train", "validation", "test"})
        self.assertEqual(first, which_set("0a7c2a8d_nohash_4.wav"))

    def test_wav_info(self) -> None:
        info = wav_info(self.data_dir / "on" / "aaaa_nohash_0.wav")
        self.assertEqual(info.sample_rate, 16000)
        self.assertEqual(info.channels, 1)
        self.assertEqual(info.frames, 16000)
        self.assertAlmostEqual(info.duration_seconds, 1.0)


if __name__ == "__main__":
    unittest.main()
