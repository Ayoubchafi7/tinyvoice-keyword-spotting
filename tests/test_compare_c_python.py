"""Tests for the C-vs-Python MFCC comparison (step 10)."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.compare_c_python import (
    compare_mfcc,
    parse_mfcc_table,
    plot_comparison,
    run_c_mfcc,
)
from src.features import SAMPLE_RATE, compute_mfcc

PROJECT_DIR = Path(__file__).resolve().parent.parent


class TestCompareLogic(unittest.TestCase):
    def test_identical_tables_have_zero_difference(self):
        table = np.arange(98 * 13, dtype=np.float64).reshape(98, 13)
        stats = compare_mfcc(table, table.copy())
        self.assertEqual(stats["max_abs_diff"], 0.0)
        self.assertEqual(stats["mean_abs_diff"], 0.0)
        self.assertEqual(stats["shape"], (98, 13))

    def test_known_difference(self):
        python = np.zeros((98, 13))
        c = np.full((98, 13), 0.5)
        c[0, 0] = 2.0
        stats = compare_mfcc(python, c)
        self.assertEqual(stats["max_abs_diff"], 2.0)
        self.assertAlmostEqual(
            stats["mean_abs_diff"], (2.0 + 0.5 * (98 * 13 - 1)) / (98 * 13)
        )

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            compare_mfcc(np.zeros((98, 13)), np.zeros((97, 13)))

    def test_parse_table(self):
        text = "\n".join(" ".join(["1.5"] * 13) for _ in range(98))
        table = parse_mfcc_table(text)
        self.assertEqual(table.shape, (98, 13))
        self.assertTrue(np.all(table == 1.5))

    def test_parse_wrong_columns_raises(self):
        with self.assertRaises(ValueError):
            parse_mfcc_table("1 2 3\n4 5 6\n")

    def test_plot_creates_png(self):
        table = np.random.default_rng(42).normal(size=(98, 13))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "c_vs_python.png"
            plot_comparison(table, table + 1e-9, "on", "clip.wav", output)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)


@unittest.skipUnless(shutil.which("cc"), "needs a C compiler")
class TestRealCProgram(unittest.TestCase):
    """Compile the real C code and compare on a synthetic tone."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.program = Path(cls.folder.name) / "mfcc_demo"
        subprocess.run(
            [
                "cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Wpedantic",
                "-o", str(cls.program),
                str(PROJECT_DIR / "c" / "mfcc_demo.c"),
                str(PROJECT_DIR / "c" / "mfcc.c"),
                "-lm",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_c_matches_python_on_sine(self):
        time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        samples = 0.5 * np.sin(2 * np.pi * 440 * time)
        python_mfcc = compute_mfcc(samples)
        c_mfcc = run_c_mfcc(samples, self.program)
        self.assertEqual(c_mfcc.shape, (98, 13))
        stats = compare_mfcc(python_mfcc, c_mfcc)
        # Hand-written FFT vs numpy: differences must stay tiny
        # compared with the MFCC value range (tens of units).
        self.assertLess(stats["max_abs_diff"], 1e-6)

    def test_c_matches_python_on_silence(self):
        samples = np.zeros(SAMPLE_RATE)
        stats = compare_mfcc(
            compute_mfcc(samples), run_c_mfcc(samples, self.program)
        )
        self.assertLess(stats["max_abs_diff"], 1e-9)


if __name__ == "__main__":
    unittest.main()
