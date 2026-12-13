# Anime-LSTM

An endless piano study-music generator in an anime / lofi / classical-piano style.

An LSTM predicts **note events**: the next note (or rest) and its length. It is trained on piano MIDI files and writes new pieces of any length as a 2-track piano MIDI file (melody plus chords).

- Runs locally on CPU: Windows, PowerShell, Python 3.13, TensorFlow/Keras.
- **Piano only.** Every training song must be 100% piano. `src/audit_piano.py` checks this.

The project started from [musikalkemist/generating-melodies-with-rnn-lstm](https://github.com/musikalkemist/generating-melodies-with-rnn-lstm). The original step-based pipeline is still included (see [The older pipeline](#the-older-step-based-pipeline)).

## Folder layout

```
src/            all code (run every script from the project root, see below)
data/           MIDI files and the preprocessed datasets - never committed
models/         current model, its vocabulary and the pause/resume backup
logs/           loss graph, training history, filter / download / audit reports
outputs/        generated music
docs/           CHANGELOG.md, PROJECT_STATE.md
Old models/     models of the older step-based pipeline (+ README.md describing each)
old_scripts/    train.py of the older pipeline
_to_delete/     review pile from the tidy-up; check it, then delete it yourself
```

Inside `data/`, the scripts expect:

```
data/
├── downloaded_midis/          anime (group "downloaded")
├── anime/                     anime (group "anime_only"), incl. anime/kenzie/
├── lofi/                      lofi (group "lofi")
├── classical_piano/           classical piano (group "classical")
├── Training_Anime+LOFI_MIDI/  filtered, piano-only copies that are actually trained on
│   └── preprocessed_dataset/  encoded datasets (events/events_dataset.json for the event model)
└── _not_piano/                songs taken out of training by audit_piano.py --move
```

## Setup

```powershell
pip install -r requirements.txt
```

## How to run

All paths in the scripts are relative to the current folder, so **always run from the project root**, in this order:

```powershell
python src/download_kenzie.py           # optional: downloads the free MIDI from kenziesmithpiano.com into data/anime/kenzie
python src/add_lofi.py --min-piano 1.0  # relaxed filter for the lofi folder -> Training_Anime+LOFI_MIDI
python src/audit_piano.py --move        # checks every training song is 100% piano; moves failures to data/_not_piano
python src/events_prep.py               # builds data/Training_Anime+LOFI_MIDI/preprocessed_dataset/events/events_dataset.json
python src/train_events.py              # trains; Ctrl+C pauses, the same command resumes
python src/event_generator.py --style lofi --minutes 3 --out outputs\name.mid
```

Notes on each step:

- **download_kenzie.py** reads the Kenzie Smith anime-MIDI page and downloads the Google Drive links. Gumroad links are listed for you to fetch by hand. It skips files you already have and writes `logs/kenzie_download_report.csv`. `--dry-run` lists what it would download.
- **add_lofi.py** is a relaxed version of the normal filter in `pre_process.py`, which needs ≥80% piano and 50–90 BPM. By default it reads `data/lofi`, accepts ≥50% piano (`--min-piano`) and 40–140 BPM, reads `.mid` and `.midi`, keeps only the piano notes and snaps them to the 1/12-beat grid. Options:
  - `--redo` re-processes and re-snaps files that are already in the training folder.
  - `--any-instrument` is **only for folders of solo-piano arrangements** whose instrument is not labelled as piano. It accepts a file only if it uses a single instrument.
  - `--src FOLDER` points it at another folder, e.g. `data/anime/kenzie`.
  - `--dry-run` shows what would be added.
  - It writes `logs/lofi_filter_report.csv`.
- **audit_piano.py** opens the *original* source file of every training song and measures the share of non-drum notes in piano programs:
  - By default, programs 0–5 count as piano: acoustic grands, plus the electric pianos common in lofi. `--programs 0-3` allows acoustic pianos only.
  - The default bar is 100% (`--min-share`).
  - Single-instrument files in `data/anime/kenzie` pass whatever their patch (`--trust`).
  - Without `--move` it only writes the report, `logs/piano_audit.csv`.
- **events_prep.py** re-encodes everything in the training folder into note events and prints a table per group. The table shows songs, events, note-length median and 95th percentile, rest share, on-beat share and average pitch.
- **train_events.py** writes `events_v2_best.keras` (best held-out epoch), `events_v2.keras` (final), `events_v2_vocab.json` and the resume backup `events_v2_backup/` to `models/`. It also writes `events_v2_training.png` (loss graph, redrawn after every epoch) and `events_v2_history.json` to `logs/`. Command-line overrides: `--epochs`, `--window`, `--stride`, `--batch`.
- **event_generator.py** also writes `<out>.txt` in the old step format, so `python src/check_runs.py <file_dataset.txt> <out>.txt` can compare it with the training data.

## How the model works

- **Tokens are events.** Each token is a note or a rest together with its length, e.g. `(64, 12 steps)` or `(rest, 6 steps)`. One beat is 12 steps. A window of 96 events covers roughly 10+ bars. The older model needed 144 tokens for 3 bars.
- **Separate pitch and duration vocabularies.** The model has two softmax outputs: the next pitch (or rest) and the next duration.
- **Extra inputs.** Besides pitch and duration, every event carries its position in the bar and the position where the next event starts, so the model has a sense of the beat. It also carries a **style tag**: `lofi`, `anime_only`, `downloaded` or `classical`, taken from the folder the song came from.
- **Durations are snapped** to 12 musical values (`QUANT_DURS` = 3, 4, 6, 8, 9, 12, 16, 18, 24, 36, 48, 96 steps), so the model does not memorise timing noise.
- **Data preparation** reuses the older pipeline's steps:
  - songs are transposed to C major / A minor;
  - a skyline encoder keeps the highest note sounding at each moment, giving a single line.
- **Training:**
  - windows of 96 events, moved 16 events at a time;
  - 10% of the songs of every group are held out;
  - the epoch with the best held-out loss is kept, and early stopping uses a patience of 6.
- **Lofi is scarce,** so its training songs are repeated more: `GROUP_REPEATS = {"anime_only": 2, "downloaded": 1, "lofi": 8, "classical": 1}`.
- **`BORROW_FOR_LOFI`** (default 30, at the top of `src/train_events.py`) also trains the calmest classical pieces with the `lofi` tag. Calmest means the fewest events per beat, no busier than 75% of the real lofi songs. These pieces are repeated `BORROW_REPEAT` (2) times. Set it to 0 to switch this off.
- **Network:**
  - embeddings for style (8), pitch (48), duration (16), position (8) and next position (8);
  - two LSTM layers of 192 units, each followed by dropout 0.4;
  - two softmax outputs.
  - Training uses Adam (1e-3, clipnorm 1.0), batch 64 and at most 60 epochs.

All of these settings are at the top of `src/train_events.py`.

## Generator options (`src/event_generator.py`)

The model picks the notes, lengths and rests. A few light safety rules apply on top, and chords are guessed from the melody bar by bar.

| Option | Default | What it does |
|---|---|---|
| `--model`, `--vocab` | `models/events_v2_best.keras`, `models/events_v2_vocab.json` | Model and vocabulary to use |
| `--minutes`, `--bpm` | 3, 70 | Length and tempo |
| `--style` | `lofi` | `lofi`, `anime_only`, `downloaded` or `classical`. A comma list rotates, e.g. `--style lofi,anime_only` |
| `--style-bars` | 16 | Bars before switching to the next style in the list |
| `--temperature` | 0.9 | Pitch randomness (lower = safer notes) |
| `--dur-temperature` | 1.0 | Note-length randomness |
| `--top-k` | 8 | Choose new notes among the k likeliest pitches (0 = off) |
| `--min-pitch`, `--max-pitch` | 57, 81 | Melody range (MIDI numbers) |
| `--pitch-center`, `--pitch-spread` | 68, 8 | Gentle pull toward a register, in semitones (spread 0 = off) |
| `--max-leap` | 9 | Largest jump between notes in semitones (0 = off) |
| `--repeat-penalty` | 0.3 | Chance multiplier for repeating the previous pitch (1 = off) |
| `--rest-scale` | 1.0 | Multiplies the chance of a rest (< 1 = fewer rests) |
| `--max-rest-share` | 0.30 | No new rest while rests fill more than this share of the last 24 events (about 2 bars) |
| `--min-note-seconds` | 0.2 | Shortest note |
| `--max-hold-beats` | 4.0 | Longest note |
| `--max-rest-beats` | 1.0 | Longest rest |
| `--scale-lock` / `--no-scale-lock` | on | Only notes of C major / A minor |
| `--chords` / `--no-chords` | on | Add a chord track (triad + 7th per bar, guessed from the melody) |
| `--out` | `ev.mid` | Output file (put it in `outputs\`) |

After generating, it prints a short report: notes vs rests, note lengths, on-beat share, average pitch and jump size.

The moods, groove patterns and anime chord loops of the older generator are **not** in the event generator yet.

## The older step-based pipeline

The original pipeline is still in `src/` and still works. It predicts the next 1/12-beat **step** (`60 _ _ _ _ _ r _ _ 64 ...`), not whole events.

```
pre_process.py ─► old_scripts/train.py ─► model_best.keras ─► make_groups.py ─► finetune.py ─► model_mix6_best.keras ─► (blend_models.py) ─► melody_generator.py
```

| Script | What it does |
|---|---|
| `src/pre_process.py` | Filters (≥80% piano, 50–90 BPM, half/double tempo corrected), transposes to C major / A minor and encodes the songs; writes `file_dataset.txt` and `mapping.json`. `SKIP_FILTERING = True` at the top re-uses the songs already filtered into the training folder |
| `old_scripts/train.py` | Trains the step model (Embedding 64 → LSTM 256 → Dropout 0.2 → Dense softmax, 144-step window) |
| `src/make_groups.py` | Splits the filtered songs by source folder into `preprocessed_dataset/groups/` (also used by `events_prep.py`) |
| `src/finetune.py` | Fine-tunes `model_best.keras` on chosen groups (`GROUP_REPEATS = {"lofi": 3, "anime_only": 1}`, lr 1e-4, frozen embedding) |
| `src/blend_models.py` | Averages the weights of two same-shape models: `python src/blend_models.py a.keras b.keras 0.5 out.keras` |
| `src/melody_generator.py` | Generates with two-stage sampling (rhythm, then pitch), a planned chord progression, **moods** (`--mood`, `--mood-bars`, `--mood-demo`), **groove** patterns (`--groove`), **anime chord loops** (`--anime-feel`) and one overall dial, `--model-trust` (default 0.3; 0 = fully arranged, 1 = almost pure model) |
| `src/check_runs.py` | Compares note and rest lengths of the training data with a generated `.txt` |

The step models never change `mapping.json`. Regenerating that file breaks every old model.

`melody_generator.py` uses `model_mix6_best.keras` by default, and `finetune.py` starts from `model_best.keras`, both looked up in the folder you run from. Both are kept in `"Old models"/`, and a byte-identical copy of each is already in the project root. Otherwise copy the file to the root, or pass `--model "Old models/model_mix6_best.keras"`.

Examples:

```powershell
python src/melody_generator.py --minutes 10 --out outputs\study.mid
python src/melody_generator.py --mood-demo --mood-bars 8   # hear every mood in turn
python src/melody_generator.py --model-trust 1.0           # almost pure model output
python src/melody_generator.py --help                      # every option
```

`"Old models"/README.md` describes each old model and how it was made.

## Credits and licences

- **Training data.** The data is other people's MIDI files and is **not included** in this repository.
  - The Kenzie Smith arrangements ([kenziesmithpiano.com](https://kenziesmithpiano.com/anime-midi/)) may not be reproduced or redistributed without her written consent.
  - For that reason `data/`, the models (`*.keras`, `Old models/`, backups), `logs/` and `outputs/` are git-ignored.
  - Check the licences before publishing any model or music made from them.
- **Ideas:**
  - the structure of the RNN-LSTM melody tutorial by [musikalkemist](https://github.com/musikalkemist/generating-melodies-with-rnn-lstm);
  - the LoFi-music-generator repo: separate pitch and duration vocabularies;
  - the EmoGAN repo: the mood idea.
  - No code was copied from the last two.
- **Libraries:** music21, pretty_midi, mido, TensorFlow/Keras, NumPy, tqdm, requests, beautifulsoup4, matplotlib.
