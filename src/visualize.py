"""Visualise example clips: waveform and spectrogram per command.

Step 2 of the project is understanding the audio before any model is
trained. This module takes the first clip (sorted by file name) of each
of the six commands and draws two pictures:

- ``waveform.png``: amplitude over time. This shows *when* the word is
  spoken inside the one-second clip and how loud it is.
- ``spectrogram.png``: frequency over time, colour = loudness. This
  shows *which pitches* make up the word, for example the hiss of the
  "s" in "stop" at high frequencies.

The spectrogram is computed by hand instead of with a library call,
because the same framing is needed later for the MFCC features:
the clip is cut into short overlapping frames (25 ms long, a new frame
every 10 ms), each frame is multiplied by a Hann window (so the frame
edges fade out smoothly) and a Fourier transform (``numpy.fft.rfft``)
tells how much energy sits in each frequency.

Dataset: Google Speech Commands v0.02, CC BY 4.0 (see README.md).
Only numpy and matplotlib are used (BSD / PSF-style licences).
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no display needed
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import COMMANDS, DEFAULT_DATA_DIR

DEFAULT_OUTPUT_DIR = Path("docs") / "images"

# Framing for the spectrogram. The same values are typical for MFCC
# features in speech recognition, so the picture matches what the
# model will see later.
FRAME_MS = 25.0  # length of one analysis frame
HOP_MS = 10.0  # distance between the starts of two frames

SOURCE_NOTE = (
    "First clip per command, Google Speech Commands v0.02 (CC BY 4.0)"
)


def load_wav(file_path: Path) -> tuple[int, np.ndarray]:
    """Load a mono 16-bit .wav file as floats between -1 and 1.

    Returns (sample_rate, samples). Raises ValueError for files that
    are not mono 16-bit, because silently guessing would hide bugs.
    """
    with wave.open(str(file_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    if channels != 1 or sample_width != 2:
        raise ValueError(
            f"{file_path}: expected mono 16-bit audio, got "
            f"{channels} channel(s), {sample_width * 8} bit"
        )
    # int16 samples range from -32768 to 32767; dividing by 32768
    # maps them to roughly -1.0 .. 1.0.
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return sample_rate, samples


def pick_examples(data_dir: Path) -> dict[str, Path]:
    """Pick the first clip (sorted by file name) of each command.

    Sorted order makes the choice deterministic: running the script
    again always produces the same pictures.
    """
    examples: dict[str, Path] = {}
    for command in COMMANDS:
        folder = data_dir / command
        clips = sorted(folder.glob("*.wav")) if folder.is_dir() else []
        if not clips:
            raise FileNotFoundError(
                f"No .wav clips in {folder}\n"
                "Download and extract the dataset first (see README.md), "
                "or pass the correct folder with --data-dir."
            )
        examples[command] = clips[0]
    return examples


def spectrogram_db(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: float = FRAME_MS,
    hop_ms: float = HOP_MS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a spectrogram in decibels.

    Returns (frequencies_hz, times_s, power_db) where power_db has
    shape (len(frequencies_hz), len(times_s)): one column per frame,
    one row per frequency. 0 dB is the loudest point of this clip.
    """
    # Remove a constant DC offset, otherwise it shows up as a bright
    # line at 0 Hz that has nothing to do with the spoken word.
    samples = samples - samples.mean()
    frame_length = int(round(sample_rate * frame_ms / 1000.0))
    hop_length = int(round(sample_rate * hop_ms / 1000.0))
    if len(samples) < frame_length:
        # Very short clips are padded with silence, the same trick
        # the feature extraction will use later.
        samples = np.pad(samples, (0, frame_length - len(samples)))

    frame_starts = range(0, len(samples) - frame_length + 1, hop_length)
    window = np.hanning(frame_length)
    columns = []
    for start in frame_starts:
        frame = samples[start : start + frame_length] * window
        spectrum = np.fft.rfft(frame)
        power = np.abs(spectrum) ** 2
        columns.append(power)
    power_matrix = np.array(columns).T  # frequencies x frames

    # Decibels compress the huge loudness range into a picture.
    # The small epsilon avoids log10(0) for silent frames.
    power_db = 10.0 * np.log10(power_matrix + 1e-12)
    power_db -= power_db.max()  # loudest point becomes 0 dB

    frequencies = np.fft.rfftfreq(frame_length, d=1.0 / sample_rate)
    times = np.array(list(frame_starts)) / sample_rate
    return frequencies, times, power_db


def _load_examples(
    data_dir: Path,
) -> dict[str, tuple[Path, int, np.ndarray]]:
    """Load the example clip of every command."""
    loaded = {}
    for command, path in pick_examples(data_dir).items():
        sample_rate, samples = load_wav(path)
        loaded[command] = (path, sample_rate, samples)
    return loaded


def plot_waveforms(data_dir: Path, output_path: Path) -> Path:
    """Draw amplitude over time for the six example clips."""
    examples = _load_examples(data_dir)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for axis, command in zip(axes.flat, COMMANDS):
        path, sample_rate, samples = examples[command]
        times = np.arange(len(samples)) / sample_rate
        axis.plot(times, samples, linewidth=0.6)
        axis.set_title(f'"{command}"  ({path.name})', fontsize=10)
        axis.set_xlim(0, 1.0)
        axis.set_ylim(-1.0, 1.0)
        axis.grid(alpha=0.3)
    fig.suptitle("Waveform: amplitude over time", fontsize=14)
    fig.text(0.5, 0.04, "time [s]", ha="center", fontsize=11)
    fig.supylabel("amplitude")
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0.02, 0.07, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_spectrograms(data_dir: Path, output_path: Path) -> Path:
    """Draw frequency over time (colour = loudness) for the examples."""
    examples = _load_examples(data_dir)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    image = None
    for axis, command in zip(axes.flat, COMMANDS):
        path, sample_rate, samples = examples[command]
        frequencies, times, power_db = spectrogram_db(samples, sample_rate)
        image = axis.imshow(
            power_db,
            origin="lower",
            aspect="auto",
            extent=(times[0], times[-1], frequencies[0], frequencies[-1]),
            vmin=-80,
            vmax=0,
            cmap="viridis",
        )
        axis.set_title(f'"{command}"  ({path.name})', fontsize=10)
        axis.set_xlim(0, 1.0)
        axis.set_ylim(0, sample_rate / 2)
    fig.suptitle(
        "Spectrogram: frequency over time "
        f"({FRAME_MS:.0f} ms frames, {HOP_MS:.0f} ms hop)",
        fontsize=14,
    )
    fig.text(0.46, 0.04, "time [s]", ha="center", fontsize=11)
    fig.supylabel("frequency [Hz]")
    # A dedicated axis keeps the colour bar clear of the subplots.
    colorbar_axis = fig.add_axes((0.925, 0.15, 0.015, 0.68))
    fig.colorbar(image, cax=colorbar_axis, label="loudness [dB, 0 = loudest]")
    fig.text(0.46, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.subplots_adjust(left=0.06, right=0.91, bottom=0.13, top=0.88,
                        hspace=0.55, wspace=0.12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create waveform and spectrogram pictures "
        "from one example clip per command."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder with the extracted dataset "
        f"(default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Folder for the pictures (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()

    for command, path in pick_examples(args.data_dir).items():
        sample_rate, samples = load_wav(path)
        print(
            f"{command:<6} {path.name}  {sample_rate} Hz, "
            f"{len(samples)} samples, {len(samples) / sample_rate:.2f} s, "
            f"max amplitude {np.abs(samples).max():.2f}"
        )
    waveform = plot_waveforms(args.data_dir, args.output_dir / "waveform.png")
    spectrogram = plot_spectrograms(
        args.data_dir, args.output_dir / "spectrogram.png"
    )
    print(f"Wrote {waveform}")
    print(f"Wrote {spectrogram}")


if __name__ == "__main__":
    main()
