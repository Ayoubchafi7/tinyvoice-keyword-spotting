"""MFCC feature extraction: turn a one-second clip into numbers.

Step 3 of the project. A neural network cannot learn well from raw
samples, so each clip is first turned into MFCCs (mel-frequency
cepstral coefficients), a compact description of how the sound is
distributed over frequencies over time. The steps are the classic
ones, written out by hand with numpy so that every step can be
explained -- and later re-implemented in C and checked against this
Python version:

1. Fix the length to exactly one second (16,000 samples): shorter
   clips are padded with silence, longer clips are cropped in the
   middle. Every clip then produces the same number of frames.
2. Remove the DC offset and normalise the loudness (peak = 1), so a
   quiet and a loud recording of the same word look similar.
3. Pre-emphasis: ``y[n] = x[n] - 0.97 * x[n-1]`` boosts the high
   frequencies, which are weaker in speech.
4. Cut the signal into overlapping frames (25 ms long, a new frame
   every 10 ms, the same framing as the spectrogram in
   ``src/visualize.py``) and multiply each frame by a Hann window.
5. Fourier transform (``numpy.fft.rfft``) of each frame, then the
   power spectrum.
6. Mel filterbank: 40 triangular filters on the mel scale, which
   spaces frequencies roughly like human hearing (fine resolution at
   low frequencies, coarse at high frequencies). The log of the
   filter energies is the log-mel spectrogram.
7. Discrete cosine transform (DCT) of each log-mel frame; the first
   13 coefficients are the MFCCs. They decorrelate the mel energies,
   so a small model can work with 13 numbers per frame instead of 40.

For a one-second clip this gives 98 frames x 13 coefficients, the
fixed-size input the CNN will get in the next step.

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

from src.dataset import COMMANDS, DEFAULT_DATA_DIR
from src.visualize import load_wav, pick_examples

DEFAULT_OUTPUT_DIR = Path("docs") / "images"

# Fixed settings for every clip. Keeping them as named constants in
# one place matters: training, the demo and the later C version must
# all use exactly the same values, otherwise the features differ.
SAMPLE_RATE = 16000  # samples per second, as in the dataset
CLIP_SAMPLES = SAMPLE_RATE  # one second per clip
FRAME_MS = 25.0  # length of one analysis frame (400 samples)
HOP_MS = 10.0  # distance between frame starts (160 samples)
FFT_SIZE = 512  # next power of two above the frame length
PRE_EMPHASIS = 0.97  # strength of the high-frequency boost
N_MELS = 40  # number of mel filters
N_MFCC = 13  # coefficients kept per frame
F_MIN = 20.0  # lowest filter frequency in Hz (below speech)
F_MAX = SAMPLE_RATE / 2  # highest frequency: Nyquist, 8000 Hz
LOG_FLOOR = 1e-10  # avoids log(0) for a completely silent clip
# Energies more than 80 dB below the loudest point of the clip are
# treated as silence. Without this limit, near-silent frames would
# get extremely negative log values and dominate the features.
DYNAMIC_RANGE = 1e-8  # 10 * log10(1e-8) = -80 dB

SOURCE_NOTE = (
    "First clip per command, Google Speech Commands v0.02 (CC BY 4.0)"
)


def hz_to_mel(frequency_hz: float) -> float:
    """Convert a frequency in Hz to the mel scale."""
    return 2595.0 * np.log10(1.0 + frequency_hz / 700.0)


def mel_to_hz(mel: float) -> float:
    """Convert a mel value back to a frequency in Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    fft_size: int = FFT_SIZE,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> np.ndarray:
    """Build the triangular mel filters.

    Returns an array of shape (n_mels, fft_size // 2 + 1): one row
    per filter, one column per frequency bin of the Fourier
    transform. Each filter rises linearly from its left edge to its
    centre frequency and falls back to zero at its right edge, and
    neighbouring filters overlap by half.
    """
    # n_mels + 2 points: the left edge of the first filter, every
    # centre, and the right edge of the last filter. They are spaced
    # evenly on the mel scale, then converted back to Hz.
    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    # Frequency of every bin of the Fourier transform.
    bin_frequencies = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)

    filterbank = np.zeros((n_mels, len(bin_frequencies)))
    for index in range(n_mels):
        left, centre, right = hz_points[index : index + 3]
        # Rising slope from left edge to centre, falling slope from
        # centre to right edge; outside [left, right] the filter
        # stays zero. np.clip keeps both slopes between 0 and 1.
        rising = (bin_frequencies - left) / (centre - left)
        falling = (right - bin_frequencies) / (right - centre)
        filterbank[index] = np.clip(np.minimum(rising, falling), 0.0, 1.0)
    return filterbank


def fix_length(samples: np.ndarray, target_length: int = CLIP_SAMPLES) -> np.ndarray:
    """Pad with silence or crop in the middle to a fixed length.

    Short clips get zeros at the end (silence). Long clips lose the
    same amount at the start and the end, so the middle -- where the
    word most likely is -- is kept.
    """
    if len(samples) < target_length:
        return np.pad(samples, (0, target_length - len(samples)))
    if len(samples) > target_length:
        start = (len(samples) - target_length) // 2
        return samples[start : start + target_length]
    return samples


def pre_emphasis(samples: np.ndarray, coefficient: float = PRE_EMPHASIS) -> np.ndarray:
    """Boost high frequencies: y[n] = x[n] - coefficient * x[n-1].

    The first sample has no predecessor, so it is kept unchanged.
    """
    emphasised = np.empty_like(samples)
    emphasised[0] = samples[0]
    emphasised[1:] = samples[1:] - coefficient * samples[:-1]
    return emphasised


def frame_signal(
    samples: np.ndarray,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    """Cut a signal into overlapping frames.

    Returns an array of shape (number_of_frames, frame_length). The
    signal must be at least one frame long; ``compute_mfcc`` makes
    sure of that by fixing the length first.
    """
    if len(samples) < frame_length:
        raise ValueError(
            f"Signal has {len(samples)} samples, "
            f"one frame needs {frame_length}"
        )
    starts = range(0, len(samples) - frame_length + 1, hop_length)
    return np.array([samples[start : start + frame_length] for start in starts])


def log_mel_spectrogram(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute log-mel energies, shape (frames, N_MELS).

    The input is expected to be prepared already (fixed length,
    normalised, pre-emphasised); ``compute_mfcc`` does that. This
    function only does framing, windowing, Fourier transform and
    the mel filterbank, so each step can be tested on its own.
    """
    frame_length = int(round(sample_rate * FRAME_MS / 1000.0))
    hop_length = int(round(sample_rate * HOP_MS / 1000.0))
    frames = frame_signal(samples, frame_length, hop_length)

    # Hann window: fade the frame edges to zero, otherwise the sharp
    # cut at the edges would create frequencies that are not in the
    # signal.
    windowed = frames * np.hanning(frame_length)

    # Power spectrum of every frame: how much energy sits in each
    # frequency bin. Dividing by the FFT size keeps the values in a
    # moderate range.
    spectrum = np.fft.rfft(windowed, n=FFT_SIZE, axis=1)
    power = np.abs(spectrum) ** 2 / FFT_SIZE

    # Each mel filter sums the power in its frequency band. The log
    # compresses the huge loudness range, like human hearing.
    # Energies far below the loudest point are floored (see
    # DYNAMIC_RANGE), so silent frames stay in a sane range.
    filterbank = mel_filterbank(sample_rate=sample_rate)
    mel_energies = power @ filterbank.T
    floor = max(LOG_FLOOR, mel_energies.max() * DYNAMIC_RANGE)
    return np.log(np.maximum(mel_energies, floor))


def dct_matrix(n_coefficients: int, n_inputs: int) -> np.ndarray:
    """DCT-II matrix of shape (n_coefficients, n_inputs).

    Multiplying a log-mel frame by this matrix gives its MFCCs. The
    scaling makes the transform orthonormal, so coefficient sizes
    stay comparable. Written out by hand (instead of scipy) so the
    same formula can be used in C later.
    """
    coefficient_index = np.arange(n_coefficients)[:, None]
    input_index = np.arange(n_inputs)[None, :]
    matrix = np.cos(
        np.pi * coefficient_index * (input_index + 0.5) / n_inputs
    )
    matrix *= np.sqrt(2.0 / n_inputs)
    matrix[0] /= np.sqrt(2.0)  # first coefficient has a smaller scale
    return matrix


def compute_mfcc(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute MFCCs for one clip, shape (98, 13) for one second.

    ``samples`` are float amplitudes roughly between -1 and 1, as
    returned by ``load_wav``. Clips that are shorter or longer than
    one second are padded or cropped, so the output shape is always
    the same -- a requirement for the model input later.
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz. "
            "Resampling is not implemented; the dataset is 16 kHz."
        )
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or len(samples) == 0:
        raise ValueError("Expected a non-empty one-dimensional signal")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Signal contains NaN or infinite values")

    samples = fix_length(samples)
    # Remove a constant DC offset, then normalise the loudness so
    # the peak is 1. Silence (peak 0) is left unchanged.
    samples = samples - samples.mean()
    peak = np.abs(samples).max()
    if peak > 0:
        samples = samples / peak
    samples = pre_emphasis(samples)

    log_mel = log_mel_spectrogram(samples, sample_rate)
    return log_mel @ dct_matrix(N_MFCC, N_MELS).T


def mfcc_for_file(file_path: Path) -> np.ndarray:
    """Load a .wav file and compute its MFCCs."""
    sample_rate, samples = load_wav(file_path)
    return compute_mfcc(samples, sample_rate)


def plot_mfccs(data_dir: Path, output_path: Path) -> Path:
    """Draw the MFCCs of the six example clips (coefficient x time)."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    image = None
    for axis, command in zip(axes.flat, COMMANDS):
        path = pick_examples(data_dir)[command]
        mfcc = mfcc_for_file(path)
        # Transposed for the picture: time on the x axis, the 13
        # coefficients on the y axis, colour = coefficient value.
        # The colour scale is clipped: coefficient 0 (the overall
        # energy) reaches about -110 in silent frames and would wash
        # out the other coefficients, which live roughly in -30..15.
        image = axis.imshow(
            mfcc.T,
            origin="lower",
            aspect="auto",
            extent=(0, 1.0, -0.5, N_MFCC - 0.5),
            vmin=-70,
            vmax=20,
            cmap="viridis",
        )
        axis.set_title(f'"{command}"  ({path.name})', fontsize=10)
        axis.set_yticks(range(0, N_MFCC, 2))
    fig.suptitle(
        f"MFCC features: {N_MFCC} coefficients x 98 frames "
        f"({FRAME_MS:.0f} ms frames, {HOP_MS:.0f} ms hop)",
        fontsize=14,
    )
    fig.text(0.46, 0.04, "time [s]", ha="center", fontsize=11)
    fig.supylabel("MFCC coefficient")
    # A dedicated axis keeps the colour bar clear of the subplots.
    colorbar_axis = fig.add_axes((0.925, 0.15, 0.015, 0.68))
    fig.colorbar(
        image, cax=colorbar_axis, label="coefficient value (colour clipped)"
    )
    fig.text(0.46, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.subplots_adjust(left=0.06, right=0.91, bottom=0.13, top=0.88,
                        hspace=0.55, wspace=0.12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute MFCC features for one example clip per "
        "command and draw them as a picture."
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
        help=f"Folder for the picture (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()

    for command, path in pick_examples(args.data_dir).items():
        mfcc = mfcc_for_file(path)
        print(
            f"{command:<6} {path.name}  MFCC shape {mfcc.shape}, "
            f"min {mfcc.min():.2f}, max {mfcc.max():.2f}, "
            f"mean {mfcc.mean():.2f}"
        )
    picture = plot_mfccs(args.data_dir, args.output_dir / "mfcc.png")
    print(f"Wrote {picture}")


if __name__ == "__main__":
    main()
