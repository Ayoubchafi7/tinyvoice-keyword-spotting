"""Noise robustness test of the first model (step 8).

In real life it is never silent. This step mixes noise into the
test clips and measures how the accuracy of the first model (step
4) falls as the noise gets louder.

Honest note about the noise: the full Google Speech Commands
download contains a ``_background_noise_`` folder with recordings
of real background sounds. The copy of the dataset in this project
only has the six command folders, so there is no real background
noise available here. Instead this test uses synthetic white
noise -- random numbers, like the hiss of an untuned radio. White
noise is a fair first test, but real noise (voices, traffic, a
kitchen) sounds different and can fool a model in other ways, so
these numbers are a first picture, not a promise for the real
world.

The loudness of the noise is given as SNR (signal-to-noise ratio)
in decibels: how much louder the speech is than the noise.

    20 dB  speech much louder than the noise (quiet room)
    10 dB  noise clearly audible
     5 dB  loud noise
     0 dB  speech and noise equally loud
    -5 dB  noise louder than the speech (very hard)

For every clip the noise is scaled so that the SNR is exact for
that clip, then MFCCs are computed from the noisy clip exactly as
in training (``src/features.py``) and the unchanged first model
predicts the command. The random noise uses a fixed seed, so the
run can be repeated. Nothing is retrained; training with noise
mixed in (data augmentation) would be the natural next step to
improve these numbers.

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

from src.dataset import DEFAULT_DATA_DIR
from src.features import CLIP_SAMPLES, compute_mfcc, fix_length
from src.train import (
    DEFAULT_MODEL_PATH,
    DEFAULT_OUTPUT_DIR,
    SOURCE_NOTE,
    load_model,
    split_files,
    standardise,
)
from src.visualize import load_wav

# SNR levels in dB, from quiet to very loud. Clean (no noise) is
# measured separately as the starting point of the curve.
SNR_LEVELS_DB = (20.0, 10.0, 5.0, 0.0, -5.0)
SEED = 42


def mix_noise_at_snr(
    samples: np.ndarray, noise: np.ndarray, snr_db: float
) -> np.ndarray:
    """Add noise to a clip so speech/noise loudness ratio = SNR.

    Loudness is measured as RMS (root mean square), the standard
    way for audio. The noise is scaled, never the speech, so the
    word itself stays exactly as recorded. A silent clip (RMS 0)
    is returned unchanged, because no SNR can be defined for it.
    """
    samples = np.asarray(samples, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if samples.shape != noise.shape:
        raise ValueError(
            f"Clip and noise must have the same shape, got "
            f"{samples.shape} and {noise.shape}"
        )
    signal_rms = float(np.sqrt(np.mean(samples**2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    if signal_rms == 0.0 or noise_rms == 0.0:
        return samples.copy()
    # SNR in dB: 20 * log10(signal_rms / noise_rms). Turned around,
    # the wanted noise RMS is signal_rms / 10^(snr_db / 20).
    wanted_noise_rms = signal_rms / 10.0 ** (snr_db / 20.0)
    return samples + noise * (wanted_noise_rms / noise_rms)


def measured_snr_db(samples: np.ndarray, noisy: np.ndarray) -> float:
    """SNR of a noisy clip, measured back from the two signals.

    Used in the tests to prove that ``mix_noise_at_snr`` really
    produces the SNR it promises.
    """
    noise = np.asarray(noisy, dtype=np.float64) - samples
    signal_rms = float(np.sqrt(np.mean(np.asarray(samples) ** 2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    if signal_rms == 0.0 or noise_rms == 0.0:
        raise ValueError("SNR is undefined for silence or no noise")
    return 20.0 * np.log10(signal_rms / noise_rms)


def noisy_features(
    clip_paths: list[Path],
    snr_db: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """MFCCs for all clips, clean (snr_db=None) or with white noise.

    Clips are first fixed to one second, like in ``compute_mfcc``,
    so the SNR is measured over exactly the samples the model
    sees. Every clip gets fresh noise from the seeded generator.
    """
    features = []
    for index, path in enumerate(clip_paths):
        _, samples = load_wav(path)
        samples = fix_length(samples, CLIP_SAMPLES)
        if snr_db is not None:
            noise = rng.standard_normal(len(samples))
            samples = mix_noise_at_snr(samples, noise, snr_db)
        features.append(compute_mfcc(samples).astype(np.float32))
        if (index + 1) % 1000 == 0:
            print(f"  MFCC features: {index + 1}/{len(clip_paths)} clips")
    return np.array(features, dtype=np.float32)


def plot_noise_robustness(
    snr_levels: list[float | None],
    accuracies: list[float],
    output_path: Path,
) -> Path:
    """Accuracy curve: clean first, then louder and louder noise."""
    # The x axis is just the order of the levels; clean has no SNR
    # number, so it gets its own label at the left.
    labels = [
        "clean" if snr is None else f"{snr:.0f} dB" for snr in snr_levels
    ]
    positions = np.arange(len(snr_levels))
    percent = [100 * accuracy for accuracy in accuracies]

    fig, axis = plt.subplots(figsize=(8.5, 5))
    axis.plot(positions, percent, marker="o", color="#4C72B0", linewidth=2)
    for position, value in zip(positions, percent):
        axis.text(
            position, value, f"{value:.2f} %",
            ha="center", va="bottom", fontsize=10,
        )
    axis.set_xticks(positions, labels)
    axis.set_xlabel("SNR (speech vs. synthetic white noise)")
    axis.set_ylabel("test accuracy [%]")
    axis.set_title(
        "Noise robustness of the first model\n"
        "synthetic white noise mixed into the test clips"
    )
    axis.set_ylim(0, 105)
    axis.grid(alpha=0.3)
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Noise robustness of the first model (step 8)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR
    )
    args = parser.parse_args()

    model, mean, std = load_model(args.model_path)
    test_paths, test_labels = split_files(args.data_dir)["test"]
    print(f"Test clips: {len(test_paths)}")

    levels: list[float | None] = [None, *SNR_LEVELS_DB]
    accuracies = []
    for snr_db in levels:
        label = "clean" if snr_db is None else f"SNR {snr_db:.0f} dB"
        print(f"{label}: computing MFCCs ...")
        # A fresh generator with the same seed per level, so every
        # level mixes the same noise shapes, only louder or quieter.
        rng = np.random.default_rng(SEED)
        features = noisy_features(test_paths, snr_db, rng)
        predictions = model.predict(standardise(features, mean, std))
        correct = int((predictions == test_labels).sum())
        accuracy = correct / len(test_labels)
        accuracies.append(accuracy)
        print(
            f"{label}: test accuracy {accuracy:.4f} "
            f"({correct}/{len(test_labels)} clips)"
        )

    picture = plot_noise_robustness(
        levels, accuracies, args.output_dir / "noise_robustness.png"
    )
    print(f"Wrote {picture}")


if __name__ == "__main__":
    main()
