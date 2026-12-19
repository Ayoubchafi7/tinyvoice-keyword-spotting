/*
 * MFCC feature extraction in C99.
 *
 * This is the same calculation as src/features.py, step for step and
 * with the same constants, so the two versions can be compared
 * directly (src/compare_c_python.py). On a microcontroller there is
 * no Python, so this C version is the part that could later run in
 * firmware.
 *
 * Fixed-size buffers only, no malloc in the core. The calculation
 * uses double here so the comparison with Python stays clean; a
 * float version for a small microcontroller is a later step.
 */
#ifndef TINYVOICE_MFCC_H
#define TINYVOICE_MFCC_H

#include <stddef.h>

/* Same constants as src/features.py. Changing one side without the
 * other would make the features differ. */
#define MFCC_SAMPLE_RATE 16000
#define MFCC_CLIP_SAMPLES 16000 /* one second */
#define MFCC_FRAME_LENGTH 400   /* 25 ms */
#define MFCC_HOP_LENGTH 160     /* 10 ms */
#define MFCC_FFT_SIZE 512
#define MFCC_N_MELS 40
#define MFCC_N_COEFFS 13
#define MFCC_N_FRAMES 98 /* (16000 - 400) / 160 + 1 */

/*
 * Compute MFCCs for one clip.
 *
 * samples: count float amplitudes, roughly between -1 and 1.
 *          Shorter clips are padded with silence, longer clips are
 *          cropped in the middle, exactly like the Python version.
 * out:     receives MFCC_N_FRAMES x MFCC_N_COEFFS coefficients.
 *
 * Returns 0 on success, -1 for invalid input (NULL or count == 0).
 * Not reentrant: it uses static work buffers, like firmware code
 * often does to keep the stack small.
 */
int mfcc_compute(const double *samples, size_t count,
                 double out[MFCC_N_FRAMES][MFCC_N_COEFFS]);

/* Mel scale conversions, exposed so the tests can check them. */
double mfcc_hz_to_mel(double frequency_hz);
double mfcc_mel_to_hz(double mel);

#endif /* TINYVOICE_MFCC_H */
