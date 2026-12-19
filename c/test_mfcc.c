/* Tests for the C MFCC implementation. Plain asserts with a small
 * counter, no test framework needed. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "mfcc.h"

#define PI 3.14159265358979323846

static int failures = 0;

static void check(int condition, const char *name)
{
    if (condition) {
        printf("ok   %s\n", name);
    } else {
        printf("FAIL %s\n", name);
        failures++;
    }
}

static double mfcc_a[MFCC_N_FRAMES][MFCC_N_COEFFS];
static double mfcc_b[MFCC_N_FRAMES][MFCC_N_COEFFS];
static double samples[MFCC_CLIP_SAMPLES];

static void make_sine(double frequency_hz, double amplitude)
{
    int i;
    for (i = 0; i < MFCC_CLIP_SAMPLES; i++) {
        samples[i] = amplitude *
                     sin(2.0 * PI * frequency_hz * i / MFCC_SAMPLE_RATE);
    }
}

int main(void)
{
    int frame, coeff, i;
    int all_finite = 1;
    double max_other = 0.0;
    double max_diff = 0.0;

    /* Mel scale round trip. */
    check(fabs(mfcc_mel_to_hz(mfcc_hz_to_mel(1000.0)) - 1000.0) < 1e-6,
          "mel round trip at 1000 Hz");
    check(mfcc_hz_to_mel(0.0) == 0.0, "0 Hz is 0 mel");

    /* Invalid input is rejected. */
    check(mfcc_compute(NULL, 100, mfcc_a) == -1, "NULL samples rejected");
    check(mfcc_compute(samples, 0, mfcc_a) == -1, "zero samples rejected");

    /* Silence: every mel energy hits the log floor, so coefficient
     * 0 is one fixed negative value and the others are ~0. */
    memset(samples, 0, sizeof(samples));
    check(mfcc_compute(samples, MFCC_CLIP_SAMPLES, mfcc_a) == 0,
          "silence computes");
    for (frame = 0; frame < MFCC_N_FRAMES; frame++) {
        for (coeff = 1; coeff < MFCC_N_COEFFS; coeff++) {
            if (fabs(mfcc_a[frame][coeff]) > max_other) {
                max_other = fabs(mfcc_a[frame][coeff]);
            }
        }
    }
    check(max_other < 1e-9, "silence: coefficients 1..12 are zero");
    check(mfcc_a[0][0] < -100.0, "silence: coefficient 0 is very negative");

    /* A sine tone gives finite values everywhere. */
    make_sine(440.0, 0.5);
    check(mfcc_compute(samples, MFCC_CLIP_SAMPLES, mfcc_a) == 0,
          "sine computes");
    for (frame = 0; frame < MFCC_N_FRAMES; frame++) {
        for (coeff = 0; coeff < MFCC_N_COEFFS; coeff++) {
            if (!isfinite(mfcc_a[frame][coeff])) {
                all_finite = 0;
            }
        }
    }
    check(all_finite, "sine: all 98x13 values finite");

    /* Deterministic: same input, same output. */
    mfcc_compute(samples, MFCC_CLIP_SAMPLES, mfcc_b);
    check(memcmp(mfcc_a, mfcc_b, sizeof(mfcc_a)) == 0,
          "same input gives same output");

    /* Loudness normalisation: a quieter copy of the same tone must
     * give (almost) the same MFCCs. */
    make_sine(440.0, 0.05);
    mfcc_compute(samples, MFCC_CLIP_SAMPLES, mfcc_b);
    for (frame = 0; frame < MFCC_N_FRAMES; frame++) {
        for (coeff = 0; coeff < MFCC_N_COEFFS; coeff++) {
            double diff = fabs(mfcc_a[frame][coeff] - mfcc_b[frame][coeff]);
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }
    check(max_diff < 1e-6, "loudness does not change MFCCs");

    /* Short input is padded with silence: half a second of tone
     * plus explicit zeros must match the padded version. */
    make_sine(440.0, 0.5);
    mfcc_compute(samples, MFCC_CLIP_SAMPLES / 2, mfcc_a);
    for (i = MFCC_CLIP_SAMPLES / 2; i < MFCC_CLIP_SAMPLES; i++) {
        samples[i] = 0.0;
    }
    mfcc_compute(samples, MFCC_CLIP_SAMPLES, mfcc_b);
    check(memcmp(mfcc_a, mfcc_b, sizeof(mfcc_a)) == 0,
          "short clip is padded with silence");

    if (failures == 0) {
        printf("All C MFCC tests passed\n");
        return 0;
    }
    printf("%d test(s) failed\n", failures);
    return 1;
}
