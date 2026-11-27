# Anime-LSTM

An LSTM that learns from anime and lofi piano MIDI files and writes new melodies for chill study music.

Based on [musikalkemist/generating-melodies-with-rnn-lstm](https://github.com/musikalkemist/generating-melodies-with-rnn-lstm). The differences from it are listed [at the bottom](#differences-from-the-tutorial).

## Pipeline

```
raw MIDI ──► pre_process.py ──► file_dataset.txt + mapping.json ──► train.py ──► model.keras ──► melody_generator.py ──► melody
```

| Script | What it does | When to run it |
|---|---|---|
| `pre_process.py` | Filters, transposes and encodes the MIDI files | Once, or again whenever the data or filters change |
| `train.py` | Trains the LSTM | Whenever you change hyperparameters |
| `melody_generator.py` | Generates a melody from a seed | Any time after training |

## Setup

```bash
pip install -r requirements.txt
```

Built with Python 3.13.

Put your `.mid` files in these folders (`data/` is gitignored):

```
data/
├── downloaded_midis/   # anime
├── anime/              # anime
├── lofi/
└── classical_piano/
```

## Usage

```bash
python pre_process.py       # writes to data/Training_Anime+LOFI_MIDI/preprocessed_dataset/
python train.py             # saves model.keras (final) and model_best.keras (lowest loss)
python melody_generator.py  # prints a generated melody
```

Training resumes on its own after an interruption, because `BackupAndRestore` keeps checkpoints in `training_backup/`.

## How preprocessing works

**1. Filter.** A song is kept only if it is at least 80% piano and its tempo is 50–90 BPM. If the detected tempo is double or half what it should be, it's corrected before the check. Drums and non-piano tracks are removed.

**2. Transpose.** Major songs are moved to C major and minor songs to A minor. This way the model learns 1 key instead of 24.

**3. Encode as a time series.** This step is the hardest one to picture. Each song becomes a sequence of symbols, with **one symbol per 1/12 of a quarter note**:

| Symbol | Meaning |
|---|---|
| `60` | Start a note (the MIDI pitch; 60 is middle C) |
| `_` | Keep holding the previous note or rest |
| `r` | Start a rest |
| `/` | End of song |

```
Sheet music:   C4 (eighth note)     rest (eighth note)    E4 (quarter note)
               ├──── 6 steps ────┤  ├──── 6 steps ────┤  ├──────── 12 steps ────────┤
Encoded:       60 _ _ _ _ _         r _ _ _ _ _          64 _ _ _ _ _ _ _ _ _ _ _
```

For a chord, only the **highest note** is kept, because the model generates a single melody line.

**4. Build the vocabulary.** All songs are joined into `file_dataset.txt`, separated by 144 `/` symbols. `mapping.json` gives each unique symbol an integer ID (for example `"60" → 23`).

## How training works

The model sees **144 steps** (12 quarter notes, or 3 bars of 4/4) and predicts **the next step**.

```
song:     60 _ _ _ _ _ r _ _ _ _ _ 64 _ _ _ _ ...
          └──────── 144 steps (input) ────────┘ ▲
                                                └── target: what comes next?

The window moves forward 12 steps (STRIDE) and repeats:
window 1: [0 ............ 143] → 144
window 2:    [12 ............ 155] → 156
window 3:       [24 ............ 167] → 168
```

### Model

```
integer IDs (144,)
   │
   ▼
Embedding (64-dim)   ← learns a vector for each symbol (replaces the tutorial's one-hot encoding)
   │
   ▼
LSTM (256 units)
   │
   ▼
Dropout (0.2)
   │
   ▼
Dense + softmax      → probability of each symbol being next
```

Loss: `sparse_categorical_crossentropy`, which accepts integer targets so they don't need to be one-hot encoded. Optimizer: Adam (learning rate 1e-3). Training: 30 epochs, batch size 128.

## How generation works

```
seed ──► model ──► probabilities ──► sample using temperature ──► add the new symbol to the seed ──┐
  ▲                                                                                                │
  └──────────── keep only the last 144 steps ◄────────────────────────────────────────────────────┘
                (stops when it predicts "/" or reaches num_steps)
```

**Temperature** controls how much risk the model takes when picking the next symbol:

| Temperature | Effect |
|---|---|
| `< 1` (e.g. 0.3) | Sticks to its most likely guess: safe but repetitive |
| `1` | Samples from the model's raw probabilities |
| `> 1` (e.g. 1.5) | Takes more chances: varied but messy |

The default is `0.7`.

## Differences from the tutorial

| | Tutorial | This repo |
|---|---|---|
| Data | German folk songs (ESAC) | Anime, lofi and classical piano MIDI files |
| Time step | 1/4 of a quarter note | 1/12 of a quarter note (allows triplets) |
| Input | One-hot vectors | Integer IDs passed to an `Embedding` layer |
| Training windows | Every step | Every 12th step (`STRIDE`), which uses about 12× less memory |
| Saved model | `model.h5` | `model.keras` |
| Inference | `model.predict()` | `model(x)`, which is much faster for one-step-at-a-time generation |
