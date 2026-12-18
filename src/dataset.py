"""Load and inspect the Google Speech Commands dataset.

This module is the first step of the project: before training anything, it
checks that the data is really there and understands its shape.

The dataset contains one folder per spoken word. Each folder holds short
``.wav`` files (about one second, 16 kHz). This project only uses six
commands that could control a small device:

    on, off, up, down, stop, go

Two text files in the dataset root, ``validation_list.txt`` and
``testing_list.txt``, name the files that belong to the validation and
test sets. Every other file belongs to the training set. The split is
made by speaker, so the same person does not appear in two sets.

The lists themselves are created with a hash function on the speaker
id (the part of the file name before ``_nohash_``): about 10 % of the
speakers go to validation, the next 10 % to testing, the rest to
training. If the list files are missing (for example because only the
six command folders were extracted), ``which_set`` below reproduces
exactly that rule.

Only the Python standard library is used here, so this step runs anywhere
without installing extra packages.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# The six commands this project recognises, in a fixed order.
# The order matters later: the model output index will follow this list.
COMMANDS: list[str] = ["on", "off", "up", "down", "stop", "go"]

# Default location of the extracted dataset, relative to the project root.
DEFAULT_DATA_DIR = Path("data") / "speech_commands"

VALIDATION_LIST = "validation_list.txt"
TESTING_LIST = "testing_list.txt"


@dataclass(frozen=True)
class WavInfo:
    """Basic properties of one .wav file."""

    sample_rate: int  # samples per second, expected: 16000
    channels: int  # expected: 1 (mono)
    frames: int  # number of samples in the file

    @property
    def duration_seconds(self) -> float:
        """Length of the clip in seconds."""
        return self.frames / self.sample_rate


def find_samples(data_dir: Path) -> dict[str, list[Path]]:
    """Return the .wav files for each command, sorted by file name.

    Raises FileNotFoundError with a helpful message if a command folder
    is missing, which usually means the dataset was not extracted yet.
    """
    samples: dict[str, list[Path]] = {}
    for command in COMMANDS:
        folder = data_dir / command
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Missing folder: {folder}\n"
                "Download and extract the dataset first (see README.md), "
                f"or pass the correct folder with --data-dir."
            )
        samples[command] = sorted(folder.glob("*.wav"))
    return samples


def count_samples(samples: dict[str, list[Path]]) -> dict[str, int]:
    """Count how many clips exist per command."""
    return {command: len(files) for command, files in samples.items()}


def read_split_list(data_dir: Path, file_name: str) -> set[str]:
    """Read a split list such as validation_list.txt.

    Each line is a path relative to the dataset root, for example
    ``on/0a7c2a8d_nohash_0.wav``. Returns an empty set if the file
    does not exist, so the caller can decide how to handle that.
    """
    list_path = data_dir / file_name
    if not list_path.is_file():
        return set()
    lines = list_path.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip()}


# Used by which_set to turn a hash value into a percentage.
MAX_NUM_WAVS_PER_CLASS = 2**27 - 1  # about 134 million


def which_set(
    file_name: str,
    validation_percentage: float = 10.0,
    testing_percentage: float = 10.0,
) -> str:
    """Return 'train', 'validation' or 'test' for one clip file name.

    This is the partitioning rule of the Speech Commands dataset: the
    speaker id (the part before ``_nohash_``) is hashed with SHA1, so
    all clips of one speaker land in the same set and the assignment
    stays stable when new clips are added.
    """
    speaker_id = re.sub(r"_nohash_.*$", "", file_name)
    hash_value = hashlib.sha1(speaker_id.encode("utf-8")).hexdigest()
    percentage_hash = (int(hash_value, 16) % (MAX_NUM_WAVS_PER_CLASS + 1)) * (
        100.0 / MAX_NUM_WAVS_PER_CLASS
    )
    if percentage_hash < validation_percentage:
        return "validation"
    if percentage_hash < validation_percentage + testing_percentage:
        return "test"
    return "train"


def split_counts(
    data_dir: Path, samples: dict[str, list[Path]]
) -> dict[str, Counter[str]]:
    """Count train / validation / test clips per command.

    A file listed in validation_list.txt is validation data, a file in
    testing_list.txt is test data, and everything else is training
    data. If both list files are missing, the hash rule in which_set
    is used instead, which produces the same assignment.
    """
    validation = read_split_list(data_dir, VALIDATION_LIST)
    testing = read_split_list(data_dir, TESTING_LIST)
    use_hash_rule = not validation and not testing

    result: dict[str, Counter[str]] = {}
    for command, files in samples.items():
        counter: Counter[str] = Counter()
        for file_path in files:
            if use_hash_rule:
                counter[which_set(file_path.name)] += 1
                continue
            relative = f"{command}/{file_path.name}"
            if relative in validation:
                counter["validation"] += 1
            elif relative in testing:
                counter["test"] += 1
            else:
                counter["train"] += 1
        result[command] = counter
    return result


def wav_info(file_path: Path) -> WavInfo:
    """Read sample rate, channel count and length of one .wav file."""
    with wave.open(str(file_path), "rb") as wav_file:
        return WavInfo(
            sample_rate=wav_file.getframerate(),
            channels=wav_file.getnchannels(),
            frames=wav_file.getnframes(),
        )


def check_first_clip_per_command(
    samples: dict[str, list[Path]],
) -> dict[str, WavInfo]:
    """Inspect the first clip of each command as a quick sanity check."""
    return {
        command: wav_info(files[0])
        for command, files in samples.items()
        if files
    }


def print_summary(data_dir: Path) -> None:
    """Print counts, split sizes and clip properties for the dataset."""
    samples = find_samples(data_dir)
    counts = count_samples(samples)
    splits = split_counts(data_dir, samples)
    total = sum(counts.values())

    print(f"Dataset folder: {data_dir}")
    print(f"Commands: {', '.join(COMMANDS)}")
    print()
    print(f"{'command':<10} {'clips':>7} {'train':>7} {'valid':>7} {'test':>7}")
    print("-" * 42)
    for command in COMMANDS:
        split = splits[command]
        print(
            f"{command:<10} {counts[command]:>7} {split['train']:>7} "
            f"{split['validation']:>7} {split['test']:>7}"
        )
    print("-" * 42)
    train_total = sum(s["train"] for s in splits.values())
    valid_total = sum(s["validation"] for s in splits.values())
    test_total = sum(s["test"] for s in splits.values())
    print(
        f"{'total':<10} {total:>7} {train_total:>7} "
        f"{valid_total:>7} {test_total:>7}"
    )
    print()
    print("First clip of each command:")
    for command, info in check_first_clip_per_command(samples).items():
        print(
            f"  {command:<6} {info.sample_rate} Hz, "
            f"{info.channels} channel(s), "
            f"{info.frames} frames, {info.duration_seconds:.2f} s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count and inspect the Speech Commands clips "
        "for the six project commands."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder with the extracted dataset "
        f"(default: {DEFAULT_DATA_DIR})",
    )
    args = parser.parse_args()
    print_summary(args.data_dir)


if __name__ == "__main__":
    main()
