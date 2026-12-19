"""Compare the C MFCC implementation against the Python version.

Step 10 of the project. The same clip samples are fed to
``src/features.py`` and to the compiled C program ``c/mfcc_demo``,
and the two 98 x 13 tables are compared number by number. Small
differences are normal (floating-point rounding, a hand-written FFT
instead of numpy's), large differences would mean a bug in one of
the two versions.

Usage:
    make -C c            # build the C program once
    python3 -m src.compare_c_python
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import COMMANDS, DEFAULT_DATA_DIR
from src.features import N_MFCC, compute_mfcc
from src.visualize import load_wav, pick_examples

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_C_PROGRAM = PROJECT_DIR / "c" / "mfcc_demo"
DEFAULT_OUTPUT = PROJECT_DIR / "docs" / "images" / "c_vs_python.png"
SOURCE_NOTE = "Google Speech Commands v0.02 (CC BY 4.0)"


def ensure_c_program(program: Path = DEFAULT_C_PROGRAM) -> Path:
    """Build the C demo with make if the binary is missing."""
    if program.is_file():
        return program
    subprocess.run(
        ["make", "-C", str(program.parent), program.name],
        check=True,
        capture_output=True,
        text=True,
    )
    if not program.is_file():
        raise FileNotFoundError(
            f"C program {program} not found and make did not create it"
        )
    return program


def parse_mfcc_table(text: str) -> np.ndarray:
    """Parse the C program output: 98 lines with 13 numbers each."""
    rows = [
        [float(value) for value in line.split()]
        for line in text.strip().splitlines()
        if line.strip()
    ]
    table = np.array(rows, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != N_MFCC:
        raise ValueError(
            f"Expected a table with {N_MFCC} columns, got shape {table.shape}"
        )
    return table


def run_c_mfcc(samples: np.ndarray, program: Path = DEFAULT_C_PROGRAM) -> np.ndarray:
    """Feed samples to the C program and return its MFCC table.

    The samples go through a temporary text file, one number per
    line, with enough digits that the text round trip does not add
    a visible error of its own.
    """
    program = ensure_c_program(program)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False
    ) as handle:
        np.savetxt(handle, np.asarray(samples, dtype=np.float64), fmt="%.17g")
        sample_path = Path(handle.name)
    try:
        result = subprocess.run(
            [str(program), str(sample_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        sample_path.unlink(missing_ok=True)
    return parse_mfcc_table(result.stdout)


def compare_mfcc(python_mfcc: np.ndarray, c_mfcc: np.ndarray) -> dict:
    """Difference statistics between two MFCC tables of equal shape."""
    python_mfcc = np.asarray(python_mfcc, dtype=np.float64)
    c_mfcc = np.asarray(c_mfcc, dtype=np.float64)
    if python_mfcc.shape != c_mfcc.shape:
        raise ValueError(
            f"Shape mismatch: Python {python_mfcc.shape} vs C {c_mfcc.shape}"
        )
    difference = np.abs(python_mfcc - c_mfcc)
    return {
        "shape": python_mfcc.shape,
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
        "rms_diff": float(np.sqrt(np.mean(difference**2))),
        "value_range": float(python_mfcc.max() - python_mfcc.min()),
    }


def plot_comparison(
    python_mfcc: np.ndarray,
    c_mfcc: np.ndarray,
    command: str,
    clip_name: str,
    output_path: Path,
) -> Path:
    """Draw Python MFCCs, C MFCCs and their absolute difference."""
    difference = np.abs(python_mfcc - c_mfcc)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for axis, table, title in [
        (axes[0], python_mfcc, "Python (numpy)"),
        (axes[1], c_mfcc, "C (hand-written FFT)"),
    ]:
        image = axis.imshow(
            table.T,
            origin="lower",
            aspect="auto",
            extent=(0, 1.0, -0.5, N_MFCC - 0.5),
            vmin=-70,
            vmax=20,
            cmap="viridis",
        )
        axis.set_title(title)
        axis.set_xlabel("time [s]")
    fig.colorbar(image, ax=axes[1], label="coefficient value (clipped)")

    diff_image = axes[2].imshow(
        difference.T,
        origin="lower",
        aspect="auto",
        extent=(0, 1.0, -0.5, N_MFCC - 0.5),
        cmap="magma",
    )
    axes[2].set_title(f"absolute difference\nmax {difference.max():.2e}")
    axes[2].set_xlabel("time [s]")
    fig.colorbar(diff_image, ax=axes[2], label="|Python - C|")
    axes[0].set_ylabel("MFCC coefficient")
    fig.suptitle(
        f'MFCC in C vs Python: "{command}" ({clip_name}), 98 x 13',
        fontsize=13,
    )
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="gray")
    fig.subplots_adjust(left=0.06, right=0.94, bottom=0.16, top=0.84,
                        wspace=0.45)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare C and Python MFCCs on one example clip."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help=f"Dataset folder (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--command", choices=COMMANDS, default="on",
        help="Which command's first clip to compare (default: on)",
    )
    parser.add_argument(
        "--c-program", type=Path, default=DEFAULT_C_PROGRAM,
        help=f"Compiled C demo (default: {DEFAULT_C_PROGRAM})",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Picture path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    clip_path = pick_examples(args.data_dir)[args.command]
    sample_rate, samples = load_wav(clip_path)
    python_mfcc = compute_mfcc(samples, sample_rate)
    c_mfcc = run_c_mfcc(samples, args.c_program)
    stats = compare_mfcc(python_mfcc, c_mfcc)

    print(f'Clip: "{args.command}" ({clip_path.name}), {len(samples)} samples')
    print(f"Table shape: {stats['shape'][0]} frames x {stats['shape'][1]} coeffs")
    print(f"Max absolute difference:  {stats['max_abs_diff']:.3e}")
    print(f"Mean absolute difference: {stats['mean_abs_diff']:.3e}")
    print(f"RMS difference:           {stats['rms_diff']:.3e}")
    print(f"MFCC value range:         {stats['value_range']:.1f}")
    picture = plot_comparison(
        python_mfcc, c_mfcc, args.command, clip_path.name, args.output
    )
    print(f"Wrote {picture}")


if __name__ == "__main__":
    main()
