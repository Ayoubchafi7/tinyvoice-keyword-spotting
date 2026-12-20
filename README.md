# TinyVoice Keyword Spotting

[![Tests](https://github.com/Ayoubchafi7/tinyvoice-keyword-spotting/actions/workflows/tests.yml/badge.svg)](https://github.com/Ayoubchafi7/tinyvoice-keyword-spotting/actions/workflows/tests.yml)

Recognise six spoken commands (`on off up down stop go`) from
one-second clips, with a model small enough for embedded hardware.

**In 30 seconds:** problem — a small device should react to a spoken
word without a cloud service. Result — **90.25 % test accuracy**
(2,204 / 2,442 clips); the small int8 model is **37.8 KB** at 86.04 %.
Start — `python3 -m unittest discover -s tests -v` and `make -C c test`
(no dataset or trained model needed for the tests).

![Demo output](docs/images/demo_output.png)

**Design decision:** MFCC features instead of raw audio, and numpy/C99
instead of a large framework. MFCCs describe the sound compactly
(98 x 13 numbers per clip), and hand-written steps stay explainable
and portable to a microcontroller. The trade-off is more code and no
ready-made TensorFlow Lite file; that limit is listed at the end.

## Results

| Result | Value |
|---|---|
| First CNN, test accuracy | **90.25 %** (2,204 / 2,442 clips) |
| Small CNN, test accuracy | 86.16 % (38,470 parameters) |
| Int8, first model | 149.9 KB, **90.25 %** (no accuracy loss) |
| Int8, small model | **37.8 KB**, 86.04 % |
| Noise limit | 66.83 % at 20 dB SNR (clean: 90.25 %) |
| MFCC in C vs Python | largest difference 5.0e-11 |
| Demo | classifies a `.wav` file with probabilities |
| Tests | Python + C tests in GitHub Actions (badge above) |

Everything is computed by hand with numpy and C99, so each step stays
explainable: dataset check, waveform/spectrogram, MFCC, CNN, confusion
matrix, smaller model, int8 quantisation, noise test, MFCC in C and a
demo. Honest limits are listed at the end.

## Goal

- Understand the audio data before training anything
- Turn each clip into MFCC features (a compact description of how the
  sound is distributed over frequencies over time)
- Train a small convolutional neural network (CNN) on those features
- Quantise the model to int8 by hand, so it could later run on a
  microcontroller (principle shown with numpy, no TensorFlow Lite file)
- Re-implement the MFCC feature extraction in C and check that it
  matches the Python version
- Provide a small demo that classifies a `.wav` file

## Architecture

```text
.wav clip (1 s, 16 kHz)
      |
      v
MFCC features 98 x 13    src/features.py  /  c/mfcc.c
      |
      v
small CNN                src/train.py
      |
      +--> evaluation    src/evaluate.py   (confusion matrix)
      +--> smaller model src/shrink_model.py
      +--> int8          src/quantize.py
      +--> noise test    src/noise_test.py
      +--> demo          src/demo.py
```

Each step is a separate module with one job, so every part can be
tested on its own. `src/dataset.py` checks the data foundation first:
clip counts, train/validation/test split, sample rate and clip length.

## Project structure

```text
tinyvoice-keyword-spotting/
├── README.md
├── LICENSE
├── requirements.txt
├── .github/workflows/tests.yml   CI: Python + C tests
├── c/                            MFCC in C99 (mfcc.c/.h, demo, tests)
├── data/                         downloaded dataset (not in git)
├── docs/images/                  waveform, MFCC, results, demo images
├── models/                       trained models (not in git)
├── src/
│   ├── dataset.py                load, count and inspect the dataset
│   ├── visualize.py              waveform and spectrogram
│   ├── features.py               MFCC features in Python
│   ├── train.py                  first small CNN
│   ├── evaluate.py               confusion matrix
│   ├── shrink_model.py           smaller model comparison
│   ├── quantize.py               int8 quantisation
│   ├── noise_test.py             noise robustness
│   ├── compare_c_python.py       C MFCC checked against Python
│   └── demo.py                   classify one .wav file
└── tests/                        Python unit tests (synthetic data)
```

## Dataset

This project uses the **Google Speech Commands Dataset, version 0.02**:
105,829 one-second `.wav` clips (16 kHz, mono) of 35 spoken English
words, recorded by many different speakers. Only the six commands
`on`, `off`, `up`, `down`, `stop` and `go` are used here.

- Source: <http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz>
- Description: Pete Warden, "Speech Commands: A Dataset for
  Limited-Vocabulary Speech Recognition", 2018,
  <https://arxiv.org/abs/1804.03209>
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  <https://creativecommons.org/licenses/by/4.0/>

The dataset itself is not stored in this repository. Download and
extract it into `data/speech_commands/`:

```bash
mkdir -p data/speech_commands
curl -L http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz \
  | tar xz -C data/speech_commands
```

The extracted folder contains one subfolder per word plus
`validation_list.txt` and `testing_list.txt`. Those two lists define
the validation and test clips; every other clip is training data. The
split is made by speaker, so the same person does not appear in two
sets — that keeps the test result honest.

## Usage

Count the clips for the six commands and check the first clip of each
command (sample rate, channels, length). This step only uses the
Python standard library:

```bash
python3 -m src.dataset
# or with an explicit dataset folder:
python3 -m src.dataset --data-dir data/speech_commands
```

## Example output

```text
$ python3 -m src.dataset
Dataset folder: data/speech_commands
Commands: on, off, up, down, stop, go

command      clips   train   valid    test
------------------------------------------
on            3845    3086     363     396
off           3745    2970     373     402
up            3723    2948     350     425
down          3917    3134     377     406
stop          3872    3111     350     411
go            3880    3106     372     402
------------------------------------------
total        22982   18355    2185    2442
```

So the six commands give 22,982 clips: 18,355 for training, 2,185 for
validation and 2,442 for testing. All clips are 16 kHz mono; most are
one second long, a few are shorter and will be padded later.

![Example output](docs/images/example_output.png)

## Understanding the audio

Before training, `src/visualize.py` draws two pictures from the first
clip of each command. The waveform shows amplitude over time: when the
word is spoken inside the one-second clip and how loud it is.

![Waveform](docs/images/waveform.png)

The spectrogram shows frequency over time, colour is loudness. Each
word has its own pattern, for example the hiss of the "s" in "stop" at
high frequencies. The spectrogram is computed by hand with numpy
(25 ms frames, 10 ms hop, Hann window, Fourier transform), because the
same framing is needed later for the MFCC features. Matplotlib only
draws the pictures.

![Spectrogram](docs/images/spectrogram.png)

```bash
python3 -m src.visualize
```

## MFCC features

`src/features.py` turns each one-second clip into MFCC features, the
numbers the model will learn from. The clip is cut into 98 frames
(25 ms long, a new frame every 10 ms). For each frame, a Mel filterbank
summarises the spectrum the way human hearing does, and a cosine
transform keeps the 13 most important coefficients. One clip becomes a
table of 98 x 13 numbers: small enough for a microcontroller, but with
enough information to recognise the word. Everything is computed by
hand with numpy, so the same steps can later be written in C.

![MFCC](docs/images/mfcc.png)

## First model

`src/train.py` trains a small CNN on the MFCC features, written with
numpy only so every step stays explainable. The network has 152,966
parameters. Training uses time shifting and dropout, so the model does
not memorise exact clip positions.

Result on the held-out test set:

- **Test accuracy: 90.25 %** (2,204 of 2,442 clips correct)
- Validation accuracy: 91.90 %

The most common errors are "go" confused with "down" and back, and
"off" sometimes heard as "up".

![Training](docs/images/training.png)

```bash
python3 -m src.train
```

## Confusion matrix

`src/evaluate.py` loads the trained model and checks it on the test
clips. The confusion matrix shows not only how often the model is
right, but exactly which commands it mixes up. The diagonal is correct,
everything else is a concrete error.

- stop is easiest: 95.62 % correct
- go is hardest: 86.32 % correct
- Most common errors: go heard as down (33 clips), down as go (31),
  off as up (25)

"Go" and "down" share a strong "o" sound and are short. "Stop" is
longer and its "s" and "t" are very distinctive.

![Confusion matrix](docs/images/confusion_matrix.png)

```bash
python3 -m src.evaluate
```

## Smaller model

`src/shrink_model.py` trains a smaller version: every layer half as
wide (8/16 filters instead of 16/32, 32 instead of 64 dense units).
Same data, same MFCCs, same settings, same seed, so the comparison is
fair.

| Model | Parameters | Size (float32) | Validation | Test |
|---|---|---|---|---|
| First model | 152,966 | 597.5 KB | 91.90 % | 90.25 % |
| Small model | 38,470 | 150.3 KB | 88.38 % | 86.16 % |

The small model is 74.8 % smaller but loses 4.09 percentage points of
accuracy. That is the real trade-off on a microcontroller: smaller
against more accurate.

![Model size](docs/images/model_size.png)

```bash
python3 -m src.shrink_model
```

## Int8 quantisation

`src/quantize.py` stores every weight as an int8 number (-127 to 127,
1 byte instead of 4) with one scale per channel, so small channels are
not destroyed. This is the quantisation principle computed by hand with
numpy, not a TensorFlow Lite file; inference here still runs in float
after dequantising.

| Model | float32 size | float32 test | int8 size | int8 test |
|---|---|---|---|---|
| First model | 597.5 KB | 90.25 % | 149.9 KB | 90.25 % |
| Small model | 150.3 KB | 86.16 % | 37.8 KB | 86.04 % |

The first model loses nothing through int8, the small model only 0.12
percentage points. Both become about 4x smaller. Small model plus int8
is only 37.8 KB, which fits well on a microcontroller.

![Quantization](docs/images/quantization.png)

```bash
python3 -m src.quantize
```

## Noise robustness

`src/noise_test.py` mixes synthetic white noise into the test clips at
exact SNR levels and measures accuracy. Our dataset copy has no real
background-noise folder, so white noise is used and labelled as such.

| Noise | Test accuracy |
|---|---|
| clean | 90.25 % |
| 20 dB, quiet noise | 66.83 % |
| 10 dB | 47.75 % |
| 5 dB | 35.54 % |
| 0 dB, noise as loud as speech | 25.92 % |
| -5 dB, noise louder | 19.94 % |

The drop is steep because training only saw clean clips and the noise
also fills the pauses. This is an honest limit of the model; training
with noise augmentation is the next step.

![Noise robustness](docs/images/noise_robustness.png)

```bash
python3 -m src.noise_test
```

## MFCC in C

A microcontroller has no Python, so `c/mfcc.c` implements the same MFCC
steps in C99, like firmware: 25 ms frames, 10 ms hop, pre-emphasis,
Hann window, a hand-written 512-point FFT, 40 Mel filters, log with an
80 dB floor and a DCT with 13 coefficients. Fixed buffers, no `malloc`
in the core.

```bash
make -C c
make -C c test
```

## C checked against Python

`src/compare_c_python.py` feeds the same "on" clip to both versions and
compares all 98 x 13 values. The largest difference is 5.0e-11, the
mean difference 2.5e-11, against a value range of 87.3. Practically
identical, only rounding. So the C code computes the same features as
Python and is ready for a microcontroller. Honest limit: the C version
still uses `double` and reads text numbers instead of `.wav`; `float`
is the next step for real hardware.

![C vs Python](docs/images/c_vs_python.png)

```bash
python3 -m src.compare_c_python
```

## Demo

`src/demo.py` classifies a single `.wav` file and prints the predicted
command with probabilities for all six words. The trained model is not
in this repository, so train it first with `python3 -m src.train`.

```bash
python3 -m src.demo path/to/clip.wav
```

```text
Predicted command: "stop" (98.2 % confident)
Probabilities:
  stop    98.2 %
  off      1.1 %
  down     0.5 %
  go       0.1 %
  up       0.1 %
  on       0.0 %
```

![Demo output](docs/images/demo_output.png)

Short clips are padded with silence to one second, long clips are
centre-cropped; the demo prints a note when it does this. File only,
no microphone.

## Continuous integration

GitHub Actions runs all Python tests and the C tests on every push and
pull request (`.github/workflows/tests.yml`). The tests build small
synthetic data themselves, so they need no dataset download and no
trained model.

## Run tests

The tests build small synthetic data themselves, so they do not need
the dataset download or a trained model:

```bash
python3 -m unittest discover -s tests -v
make -C c test
```

GitHub Actions runs both on every push and pull request.

## What I learned

- Checking the data first (counts per class, split sizes, sample rate)
  prevents training on a broken or unbalanced dataset
- A speaker-based train/validation/test split matters: if the same
  voice were in training and test data, the accuracy would look
  better than it really is
- Keeping the label order fixed in one list (`COMMANDS`) avoids
  confusion between the data code and the model output
- Audio becomes numbers in steps: waveform, spectrogram, then MFCCs
  (98 x 13 numbers per clip) that a small model can learn from
- A confusion matrix shows exactly which words are mixed up
  (go/down, off/up), not only one accuracy number
- Smaller is a trade-off: half-width layers made the model 74.8 %
  smaller but cost 4.09 percentage points of accuracy
- Int8 quantisation can shrink a model about 4x almost for free:
  90.25 % before and after for the first model
- A model trained only on clean clips fails fast in noise
  (66.83 % already at 20 dB SNR); measuring that limit honestly
  matters more than hiding it
- The same MFCC steps in C (own FFT, no `malloc`) match Python to
  5.0e-11, which is how firmware code can be trusted

## Limitations

- No microphone and no real board: the demo classifies `.wav` files,
  and everything runs on a normal computer first
- Noise robustness is weak because training used clean clips only;
  the noise test uses synthetic white noise, not real recordings
- Int8 is the quantisation principle computed with numpy, not a
  TensorFlow Lite file, and inference still runs in float after
  dequantising
- The C MFCC still uses `double` and reads text numbers instead of
  `.wav`; `float` and a real audio input are the next hardware steps
- The trained model and dataset are not in this repository; train
  first with `python3 -m src.train` before using the demo
- The test set was used for several comparisons (smaller model, int8,
  noise). A stricter setup would compare models on the validation set
  only and use the test set once for the final number.
- Only six English commands, one second each; other words, longer
  speech and unknown-word rejection are not covered

## Next steps

- Train with noise augmentation so the model learns background noise
- Real background-noise recordings instead of synthetic white noise
- `float` C version and, later, a real microcontroller board
- Unknown-word / silence class so the device can say "not a command"

## Licence

Code: MIT, see [LICENSE](LICENSE).
Dataset: Google Speech Commands v0.02, CC BY 4.0 (see above).

## Author

Ayoub Chafi — Applied Artificial Intelligence, specialisation
KI & Embedded Systems, FH Westküste
