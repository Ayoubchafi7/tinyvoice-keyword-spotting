/*
 * Small demo: read audio samples as plain text numbers and print
 * the 98 x 13 MFCC table.
 *
 * Input format: whitespace-separated decimal numbers, for example
 * "0.01 -0.02 0.03 ...", roughly between -1 and 1 at 16 kHz.
 * This simple format is deliberate: the Python comparison script
 * (src/compare_c_python.py) feeds exactly the same samples to both
 * versions, and a .wav reader can be added later without touching
 * the MFCC core.
 *
 * Usage:
 *   ./mfcc_demo samples.txt
 *   cat samples.txt | ./mfcc_demo
 */
#include <stdio.h>
#include <stdlib.h>

#include "mfcc.h"

/* At most 10 seconds of input; longer input is an error here
 * instead of silently growing memory. mfcc_compute itself pads or
 * crops to one second. */
#define MAX_SAMPLES 160000

static double samples[MAX_SAMPLES];
static double mfcc[MFCC_N_FRAMES][MFCC_N_COEFFS];

int main(int argc, char **argv)
{
    FILE *input = stdin;
    size_t count = 0;
    int frame, coeff;

    if (argc > 2) {
        fprintf(stderr, "Usage: %s [samples.txt]\n", argv[0]);
        return 1;
    }
    if (argc == 2) {
        input = fopen(argv[1], "r");
        if (input == NULL) {
            fprintf(stderr, "Cannot open %s\n", argv[1]);
            return 1;
        }
    }

    while (count < MAX_SAMPLES &&
           fscanf(input, "%lf", &samples[count]) == 1) {
        count++;
    }
    if (input != stdin) {
        fclose(input);
    }
    if (count == 0) {
        fprintf(stderr, "No samples read\n");
        return 1;
    }

    if (mfcc_compute(samples, count, mfcc) != 0) {
        fprintf(stderr, "MFCC computation failed\n");
        return 1;
    }

    for (frame = 0; frame < MFCC_N_FRAMES; frame++) {
        for (coeff = 0; coeff < MFCC_N_COEFFS; coeff++) {
            printf("%s%.10f", coeff == 0 ? "" : " ", mfcc[frame][coeff]);
        }
        printf("\n");
    }
    return 0;
}
