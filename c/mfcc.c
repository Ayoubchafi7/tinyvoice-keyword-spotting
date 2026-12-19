/*
 * MFCC feature extraction in C99: same steps as src/features.py.
 *
 * 1. Fix the length to 16,000 samples (pad silence / crop middle).
 * 2. Remove DC offset, normalise peak to 1.
 * 3. Pre-emphasis y[n] = x[n] - 0.97 * x[n-1].
 * 4. Frames of 400 samples (25 ms), hop 160 (10 ms), Hann window.
 * 5. 512-point FFT per frame, power spectrum.
 * 6. 40 triangular mel filters (20 Hz to 8,000 Hz), log energies
 *    with an 80 dB floor below the loudest point.
 * 7. DCT-II, keep the first 13 coefficients.
 *
 * Result: 98 frames x 13 coefficients.
 */
#include "mfcc.h"

#include <math.h>
#include <string.h>

#define PRE_EMPHASIS 0.97
#define F_MIN_HZ 20.0
#define F_MAX_HZ (MFCC_SAMPLE_RATE / 2.0)
#define LOG_FLOOR 1e-10
#define DYNAMIC_RANGE 1e-8 /* -80 dB */
#define N_BINS (MFCC_FFT_SIZE / 2 + 1)
#define PI 3.14159265358979323846

/* Static work buffers: fixed memory, no malloc, small stack.
 * This makes mfcc_compute not reentrant, which is fine for one
 * audio stream and normal in firmware. */
static double signal[MFCC_CLIP_SAMPLES];
static double log_mel[MFCC_N_FRAMES][MFCC_N_MELS];
static double filterbank[MFCC_N_MELS][N_BINS];
static double fft_real[MFCC_FFT_SIZE];
static double fft_imag[MFCC_FFT_SIZE];

double mfcc_hz_to_mel(double frequency_hz)
{
    return 2595.0 * log10(1.0 + frequency_hz / 700.0);
}

double mfcc_mel_to_hz(double mel)
{
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

/* Triangular mel filters, same construction as mel_filterbank()
 * in Python: 42 points evenly spaced on the mel scale, each filter
 * rises to its centre and falls back to zero. */
static void build_filterbank(void)
{
    double hz_points[MFCC_N_MELS + 2];
    double mel_min = mfcc_hz_to_mel(F_MIN_HZ);
    double mel_max = mfcc_hz_to_mel(F_MAX_HZ);
    int i, bin;

    for (i = 0; i < MFCC_N_MELS + 2; i++) {
        double mel = mel_min + (mel_max - mel_min) * i / (MFCC_N_MELS + 1);
        hz_points[i] = mfcc_mel_to_hz(mel);
    }

    for (i = 0; i < MFCC_N_MELS; i++) {
        double left = hz_points[i];
        double centre = hz_points[i + 1];
        double right = hz_points[i + 2];
        for (bin = 0; bin < N_BINS; bin++) {
            double freq = (double)bin * MFCC_SAMPLE_RATE / MFCC_FFT_SIZE;
            double rising = (freq - left) / (centre - left);
            double falling = (right - freq) / (right - centre);
            double weight = rising < falling ? rising : falling;
            if (weight < 0.0) {
                weight = 0.0;
            }
            if (weight > 1.0) {
                weight = 1.0;
            }
            filterbank[i][bin] = weight;
        }
    }
}

/* Iterative radix-2 FFT (Cooley-Tukey), size must be a power of 2.
 * Written out by hand instead of using a library, so every step can
 * be explained and later moved to a microcontroller. */
static void fft(double *real, double *imag, int size)
{
    int i, j, length;

    /* Bit-reversal permutation: reorder the input so the butterfly
     * stages below can work in place. */
    for (i = 1, j = 0; i < size; i++) {
        int bit = size >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            double tmp = real[i];
            real[i] = real[j];
            real[j] = tmp;
            tmp = imag[i];
            imag[i] = imag[j];
            imag[j] = tmp;
        }
    }

    /* Butterfly stages: combine transforms of size 2, 4, 8, ... */
    for (length = 2; length <= size; length <<= 1) {
        double angle = -2.0 * PI / length;
        double w_real = cos(angle);
        double w_imag = sin(angle);
        int half = length / 2;
        for (i = 0; i < size; i += length) {
            double cur_real = 1.0;
            double cur_imag = 0.0;
            for (j = 0; j < half; j++) {
                int even = i + j;
                int odd = i + j + half;
                double odd_real = real[odd] * cur_real - imag[odd] * cur_imag;
                double odd_imag = real[odd] * cur_imag + imag[odd] * cur_real;
                real[odd] = real[even] - odd_real;
                imag[odd] = imag[even] - odd_imag;
                real[even] += odd_real;
                imag[even] += odd_imag;
                double next_real = cur_real * w_real - cur_imag * w_imag;
                cur_imag = cur_real * w_imag + cur_imag * w_real;
                cur_real = next_real;
            }
        }
    }
}

int mfcc_compute(const double *samples, size_t count,
                 double out[MFCC_N_FRAMES][MFCC_N_COEFFS])
{
    size_t i;
    int frame, bin, mel, coeff;
    double mean = 0.0;
    double peak = 0.0;
    double max_energy = 0.0;
    double floor_value;

    if (samples == NULL || out == NULL || count == 0) {
        return -1;
    }

    /* 1. Fix length: pad with silence or crop in the middle. */
    memset(signal, 0, sizeof(signal));
    if (count <= MFCC_CLIP_SAMPLES) {
        memcpy(signal, samples, count * sizeof(double));
    } else {
        size_t start = (count - MFCC_CLIP_SAMPLES) / 2;
        memcpy(signal, samples + start, MFCC_CLIP_SAMPLES * sizeof(double));
    }

    /* 2. Remove DC offset and normalise loudness (peak = 1). */
    for (i = 0; i < MFCC_CLIP_SAMPLES; i++) {
        mean += signal[i];
    }
    mean /= MFCC_CLIP_SAMPLES;
    for (i = 0; i < MFCC_CLIP_SAMPLES; i++) {
        signal[i] -= mean;
        if (fabs(signal[i]) > peak) {
            peak = fabs(signal[i]);
        }
    }
    if (peak > 0.0) {
        for (i = 0; i < MFCC_CLIP_SAMPLES; i++) {
            signal[i] /= peak;
        }
    }

    /* 3. Pre-emphasis, from back to front so x[n-1] is still the
     * original sample. The first sample stays unchanged. */
    for (i = MFCC_CLIP_SAMPLES - 1; i >= 1; i--) {
        signal[i] = signal[i] - PRE_EMPHASIS * signal[i - 1];
    }

    build_filterbank();

    /* 4-6. Frame, Hann window, FFT, power, mel energies. */
    for (frame = 0; frame < MFCC_N_FRAMES; frame++) {
        int start = frame * MFCC_HOP_LENGTH;
        int n;
        for (n = 0; n < MFCC_FFT_SIZE; n++) {
            if (n < MFCC_FRAME_LENGTH) {
                /* Hann window, same formula as numpy.hanning:
                 * 0.5 - 0.5 * cos(2*pi*n / (N-1)). */
                double window =
                    0.5 - 0.5 * cos(2.0 * PI * n / (MFCC_FRAME_LENGTH - 1));
                fft_real[n] = signal[start + n] * window;
            } else {
                fft_real[n] = 0.0; /* zero padding to 512 */
            }
            fft_imag[n] = 0.0;
        }
        fft(fft_real, fft_imag, MFCC_FFT_SIZE);

        for (mel = 0; mel < MFCC_N_MELS; mel++) {
            double energy = 0.0;
            for (bin = 0; bin < N_BINS; bin++) {
                double power = (fft_real[bin] * fft_real[bin] +
                                fft_imag[bin] * fft_imag[bin]) /
                               MFCC_FFT_SIZE;
                energy += power * filterbank[mel][bin];
            }
            log_mel[frame][mel] = energy; /* log comes below */
            if (energy > max_energy) {
                max_energy = energy;
            }
        }
    }

    /* Log with the 80 dB floor, like the Python version. */
    floor_value = max_energy * DYNAMIC_RANGE;
    if (floor_value < LOG_FLOOR) {
        floor_value = LOG_FLOOR;
    }
    for (frame = 0; frame < MFCC_N_FRAMES; frame++) {
        for (mel = 0; mel < MFCC_N_MELS; mel++) {
            double energy = log_mel[frame][mel];
            log_mel[frame][mel] = log(energy > floor_value ? energy
                                                            : floor_value);
        }
    }

    /* 7. DCT-II, orthonormal scaling, first 13 coefficients. */
    for (frame = 0; frame < MFCC_N_FRAMES; frame++) {
        for (coeff = 0; coeff < MFCC_N_COEFFS; coeff++) {
            double scale = sqrt(2.0 / MFCC_N_MELS);
            double sum = 0.0;
            if (coeff == 0) {
                scale /= sqrt(2.0);
            }
            for (mel = 0; mel < MFCC_N_MELS; mel++) {
                sum += log_mel[frame][mel] *
                       cos(PI * coeff * (mel + 0.5) / MFCC_N_MELS);
            }
            out[frame][coeff] = scale * sum;
        }
    }
    return 0;
}
