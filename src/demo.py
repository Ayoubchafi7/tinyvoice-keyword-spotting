"""Demo: classify one .wav file with the trained model.

Step 11 of the project. Everything before this step worked on the
whole dataset; the demo is the first piece that behaves like the
finished device: one spoken command goes in, one answer comes out.

    python3 -m src.demo data/speech_commands/on/004ae714_nohash_0.wav

The file must be mono 16-bit audio at 16 kHz, like the dataset clips
(``src/visualize.py`` explains the loading). A clip that is shorter
than one second is padded with silence, a longer one is cropped in
the middle -- the same rule the MFCC extraction used in training
(``fix_length`` in ``src/features.py``), so the model sees exactly
the kind of input it was trained on. The demo prints a note when it
pads or crops, instead of silently changing the clip.

The trained model is not in the repository (it is a generated file,
see ``.gitignore``). Train it first with ``python3 -m src.train``;
the demo says so clearly if the model file is missing.

Dataset: Google Speech Commands v0.02, CC BY 4.0 (see README.md).
Only numpy and matplotlib are used (BSD / PSF-style licences).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from src.dataset import COMMANDS
from src.features import CLIP_SAMPLES, SAMPLE_RATE, compute_mfcc
from src.train import DEFAULT_MODEL_PATH, SmallCNN, load_model, standardise
from src.visualize import load_wav


def classify_samples(
    samples: np.ndarray,
    model: SmallCNN,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Probabilities for the six commands for one clip of samples.

    ``samples`` are float amplitudes roughly between -1 and 1 at
    16 kHz. The MFCCs are standardised with the training values that
    were saved with the model -- using any other values would give
    the network a different input than it was trained on.
    """
    mfcc = compute_mfcc(samples, SAMPLE_RATE)
    inputs = standardise(mfcc[np.newaxis], mean, std)
    return model.forward(inputs)[0]


def classify_file(
    file_path: Path, model_path: Path = DEFAULT_MODEL_PATH
) -> tuple[np.ndarray, list[str]]:
    """Classify one .wav file; return (probabilities, notes).

    The notes describe anything the user should know about the
    input, for example that a short clip was padded with silence.
    """
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Train the model first (needs the dataset, see README.md):\n"
            "    python3 -m src.train"
        )
    if not file_path.is_file():
        raise FileNotFoundError(f"No such .wav file: {file_path}")

    sample_rate, samples = load_wav(file_path)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"{file_path}: expected {SAMPLE_RATE} Hz audio, got "
            f"{sample_rate} Hz. Resampling is not implemented; "
            "convert the file to 16 kHz mono first."
        )

    notes: list[str] = []
    if len(samples) < CLIP_SAMPLES:
        notes.append(
            f"Clip is {len(samples) / SAMPLE_RATE:.2f} s long, "
            "padded with silence to 1.00 s."
        )
    elif len(samples) > CLIP_SAMPLES:
        notes.append(
            f"Clip is {len(samples) / SAMPLE_RATE:.2f} s long, "
            "cropped in the middle to 1.00 s."
        )
    if not np.any(samples):
        notes.append("Clip is completely silent.")

    model, mean, std = load_model(model_path)
    return classify_samples(samples, model, mean, std), notes


def format_result(
    file_path: Path, probabilities: np.ndarray, notes: list[str]
) -> str:
    """Human-readable result: best command first, then all six."""
    best = int(probabilities.argmax())
    lines = [f"File: {file_path}"]
    lines.extend(f"Note: {note}" for note in notes)
    lines.append(
        f'Predicted command: "{COMMANDS[best]}" '
        f"({100 * probabilities[best]:.1f} % confident)"
    )
    lines.append("Probabilities:")
    # Sorted from most to least likely, so the answer is on top.
    for index in np.argsort(probabilities)[::-1]:
        lines.append(
            f"  {COMMANDS[index]:<6} {100 * probabilities[index]:5.1f} %"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Classify one spoken command in a .wav file "
        f"({' / '.join(COMMANDS)})."
    )
    parser.add_argument("wav_file", type=Path, help="Mono 16-bit 16 kHz .wav file")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Trained model file (default: {DEFAULT_MODEL_PATH})",
    )
    args = parser.parse_args(argv)

    try:
        probabilities, notes = classify_file(args.wav_file, args.model_path)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(format_result(args.wav_file, probabilities, notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
