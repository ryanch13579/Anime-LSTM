# Anime-LSTM

An LSTM that learns from anime and lofi piano MIDI files and writes new melodies for chill study music.

Based on [musikalkemist/generating-melodies-with-rnn-lstm](https://github.com/musikalkemist/generating-melodies-with-rnn-lstm). The differences from it are listed [at the bottom](#differences-from-the-tutorial).

## Pipeline

```
raw MIDI ──► pre_process.py ──► file_dataset.txt + mapping.json ──► train.py ──► model_best.keras ─┐
                                                                                                    │
      ┌─────────────────────────────────────────────────────────────────────────────────────────────┘
      ▼
make_groups.py ──► finetune.py ──► model_mix6_best.keras ──► (optional) blend_models.py ──► melody_generator.py ──► mel.mid
```

| Script | What it does | When to run it |
|---|---|---|
| `pre_process.py` | Filters, transposes and encodes the MIDI files | Once, or again whenever the data or filters change |
| `train.py` | Trains the LSTM on all the data | Whenever you change hyperparameters |
| `make_groups.py` | Splits the filtered songs by source (anime, lofi, classical) | Once, before fine-tuning |
| `finetune.py` | Continues training the base model on only the chosen styles | After training, to steer the style |
| `blend_models.py` | Averages the weights of two models | Optional, to mix two styles |
| `melody_generator.py` | Generates a melody with a chord accompaniment and saves it as a MIDI file | Any time after training |
| `check_runs.py` | Compares note and rest lengths in the training data with a generated melody | When tuning generation settings |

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
python make_groups.py       # splits the songs by source into preprocessed_dataset/groups/
python finetune.py          # saves model_mix6_best.keras (fine-tuned on lofi + anime)
python melody_generator.py  # writes mel.mid (30 minutes at 70 BPM) and mel.mid.txt
```

`melody_generator.py` uses `model_mix6_best.keras` by default. To use another model, pass `--model`, for example `--model model_best.keras` for the base model.

Trained models (`*.keras`), MIDI files and `.txt` outputs are gitignored, so you need to train your own.

`pre_process.py` has `SKIP_FILTERING = True` at the top. It reuses the songs already filtered into `data/Training_Anime+LOFI_MIDI/` and only re-encodes them. Set it to `False` the first time, or when the raw MIDI files or filters change.

Some generation examples:

```bash
python melody_generator.py --minutes 10 --bpm 65 --temperature 1.0
python melody_generator.py --no-chords                  # melody only
python melody_generator.py --chord-style arp            # rolling arpeggios instead of one held chord per bar
python melody_generator.py --harmony free --groove 0    # old behaviour: no planned progression or groove
python melody_generator.py --no-scale-lock --top-k 0    # raw model output, no key lock or top-k
python melody_generator.py --model model_best.keras     # use the base model instead of the fine-tuned one
```

Run `python melody_generator.py --help` for every option.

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

The encoding is a **skyline**: at every step, the highest pitch sounding is kept, because the model generates a single melody line. It uses each note's real offset in the score, so notes that overlap (or a melody played over chords) are encoded correctly. `_` is used only while the same note keeps sounding. If the same pitch is struck again, a new symbol is written.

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

## Training results

| Run | Accuracy | Loss |
|---|---|---|
| 1 | 0.9183 | 0.3821 |
| 2 | 0.9074 | 0.4920 |

Accuracy looks high partly because most steps are `_` (hold), which is easy to predict. Whether the melodies sound good matters more, so listen to the outputs in `Results/`.

## Fine-tuning on one style

The base model learns from every source at once, and lofi is only about 1% of the music, so its style barely shows. Fine-tuning (transfer learning) takes the trained model and keeps training it gently on just the styles you want.

**1. Split by source.** `make_groups.py` re-encodes the already-filtered songs and sorts them by the folder they came from (`anime_only`, `downloaded`, `lofi`, `classical`). It writes one file per song to `preprocessed_dataset/groups/<group>/` plus a joined `file_dataset_<group>.txt`. It doesn't change `mapping.json`, so the trained model stays valid. It also prints a table comparing the groups (share of holds and rests, note density, typical note length, average pitch).

**2. Fine-tune.** `finetune.py` loads `model_best.keras` and trains it on the groups in `GROUP_REPEATS`. The settings are at the top of the file:

| Setting | Default | Why |
|---|---|---|
| `GROUP_REPEATS` | `{"lofi": 3, "anime_only": 1}` | Repeats lofi's training songs so it makes up more of the mix |
| `LEARNING_RATE` | 1e-4 | 10× lower than in training, so the model is nudged rather than retrained |
| `FREEZE_EMBEDDING` | `True` | Keeps the learned note vectors and only adapts the LSTM and output layer |
| `STRIDE` | 6 | Smaller than in training, to get more windows from the smaller data set |
| `VAL_FRACTION` | 0.1 | 10% of each group's songs are held out (never repeated) to catch overfitting |
| `EPOCHS` | 10 | Early stopping (patience 3) usually ends it sooner |

It prints the held-out loss before and after fine-tuning, so you can see whether it helped, and saves `<OUT_NAME>_best.keras` (lowest held-out loss) and `<OUT_NAME>.keras`.

**3. Blend (optional).** `blend_models.py` averages the weights of two models with the same shape. This works well when both were fine-tuned from the same base model:

```bash
python blend_models.py model_best.keras model_mix6_best.keras 0.5 model_blend50.keras
```

The third argument is how much of the second model to use (0.0 = all first model, 1.0 = all second). Try 0.3, 0.5 and 0.7 and listen.

## How generation works

```
seed ──► model ──► probabilities ──► two-stage sampling ──► add the new symbol to the context ──┐
  ▲                                                                                             │
  └──────────── keep only the last 144 steps ◄─────────────────────────────────────────────────┘
                (runs until the requested length is reached)
```

Generation runs for a set length (`--minutes` × `--bpm`, 30 minutes at 70 BPM by default) and shows a progress bar. When the model predicts `/` (end of song), the context is reset and a new piece starts, so the output always fills the requested time.

### Chord progression first

With `--harmony progression` (the default), the chords are planned **before** the melody. One chord per bar is taken from a list of common 4-chord loops in C major / A minor (for example C–Am–F–G or Am–F–C–G). Each loop plays twice, then a different loop follows. The melody is then steered toward the current chord:

| Rule | Option | Default |
|---|---|---|
| How strongly melody notes favour the current chord's notes (including its 7th) | `--chord-pull` | 3.0 (1 = off) |
| A melody note that clashes with the next chord stops at the bar line, so melody and chords change together | `--bar-lock` / `--no-bar-lock` | on |

`--harmony free` gives the old behaviour: the melody is generated on its own and chords are guessed from it afterwards (see [Chord accompaniment](#chord-accompaniment)).

### Two-stage sampling

Sampling raw model output gave melodies with notes stuck for a long time, long silences, clicks and wrong notes. Each step is now picked in two stages:

**Stage 1: rhythm.** Decide whether this step is a hold (`_`), a rest (`r`), an end of song (`/`) or a new note, using the model's own probabilities. Temperature doesn't change this stage, so the rhythm stays like the training data. Rules on top:

| Rule | Option | Default |
|---|---|---|
| Shortest note (shorter ones sound like clicks) | `--min-note-seconds` (or `--min-note-steps`) | 0.35 s |
| Shortest rest | `--min-rest-steps` (or `--min-rest-seconds`) | 3 steps (a 16th note) |
| Longest held note | `--max-hold-beats` | 3 beats |
| Longest silence | `--max-rest-beats` | 0.75 beats |
| Fewer or more rests | `--rest-scale` | 0.7 (30% fewer than the model's own) |
| More or fewer new notes | `--onset-boost` | 1.0 (the model's own rhythm) |
| Keep note density at a target, adjusting the boost automatically | `--target-density` | 0.12 (the training data is about 0.13; 0 = off) |
| Follow a repeating rhythm pattern per bar, for a steady beat | `--groove` | 0.85 (0 = off, 1 = strict) |
| Line new notes up with the beat grid (used only when `--groove` is 0) | `--beat-snap` | 0.8 |

The groove patterns are simple bar rhythms (steady quarter notes, an eighth-note pickup into beat 3, a long-short feel, and so on). One pattern is held for 4 bars, then another is picked.

**Stage 2: pitch.** If a new note starts, choose which one:

| Rule | Option | Default |
|---|---|---|
| Temperature | `--temperature` | 0.9 |
| Only pick from the k likeliest pitches | `--top-k` | 8 |
| Block notes outside C major / A minor | `--scale-lock` / `--no-scale-lock` | on |
| Melody range, so it stays above the chords and doesn't go shrill | `--min-pitch`, `--max-pitch` | 60–79 (middle C to G5) |
| Gently pull the melody toward a register | `--pitch-center`, `--pitch-spread` | 68 (about G#4), ±5 semitones |
| Largest jump between two notes | `--max-leap` | 7 semitones (a fifth) |
| Prefer small steps over jumps | `--step-bias` | 1.0 (0 = off, 2 = strong) |
| Make repeating the previous pitch less likely | `--repeat-penalty` | 0.05 |

**Temperature** controls how much risk the model takes when picking a pitch:

| Temperature | Effect |
|---|---|
| `< 1` (e.g. 0.3) | Sticks to its most likely guess: safe but repetitive |
| `1` | Samples from the model's raw probabilities |
| `> 1` (e.g. 1.5) | Takes more chances: varied but messy |

### Chord accompaniment

By default the chords come from the planned progression above. With `--harmony free`, one chord is picked for each bar after the melody is generated, from the six diatonic triads in C major (C, Dm, Em, F, G, Am). The choice is based on:

- how many of the bar's melody notes are in the chord
- whether the chord follows the previous one naturally (for example G → C, F → G)
- whether the bar's first note is in the chord, or is its root

The chords are played below middle C, softer than the melody, either as one held chord per bar with an added 7th for a warmer lofi sound (`--chord-style block`, the default) or as rolling eighth-note arpeggios (`--chord-style arp`). The first 16 chords are printed when the file is saved.

### Dynamics

With `--humanize` (the default), note volumes vary instead of all being the same: the melody is soft overall, with accents on the beat, slightly louder long notes and a little random variation. The chords also vary slightly. `--no-humanize` uses one fixed volume.

### Output

- `mel.mid` (or `--out`): the melody and chords as a 2-track piano MIDI file
- `mel.mid.txt`: the generated symbols, which can be compared with the training data:

```bash
python check_runs.py data/Training_Anime+LOFI_MIDI/preprocessed_dataset/file_dataset.txt mel.mid.txt
```

This prints the median, 95th and 99th percentile, and longest note and rest lengths for each file.

## Results

`Results/` holds the melody saved after each round of changes, from `mel_v1` (first working version) to `mel_v9` (the latest).

## Differences from the tutorial

| | Tutorial | This repo |
|---|---|---|
| Data | German folk songs (ESAC) | Anime, lofi and classical piano MIDI files |
| Time step | 1/4 of a quarter note | 1/12 of a quarter note (allows triplets) |
| Input | One-hot vectors | Integer IDs passed to an `Embedding` layer |
| Training windows | Every step | Every 12th step (`STRIDE`), which uses about 12× less memory |
| Saved model | `model.h5` | `model.keras` |
| Overlapping notes | Not needed (the folk songs are single melody lines) | Skyline: the highest note sounding at each step, using real offsets |
| Inference | `model.predict()` | A compiled `tf.function`, which is much faster for one-step-at-a-time generation |
| Sampling | Temperature only | Two-stage sampling (rhythm, then pitch) with key lock, top-k, length limits, a repeat penalty, groove patterns and pitch range / leap limits |
| Harmony | None | A chord progression is planned first and the melody is steered toward it |
| Generation length | Stops at `/` or a step limit | A set number of minutes. A new piece starts whenever the model predicts `/` |
| Output | Melody only | Melody plus chord accompaniment, with varied note volumes |
| Style control | One model for all the data | Fine-tuning on chosen styles, plus weight blending between models |
