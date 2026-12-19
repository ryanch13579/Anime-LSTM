# Anime LSTM

An endless study-music generator. An LSTM trained on piano MIDI (anime arrangements, lofi piano and classical piano) writes the melody, and the output is a piano-only MIDI file of any length.

- **Piano only.** Every training song must be 100% piano, and the output uses piano sounds only (General MIDI programs 0–5).
- **The AI melody is the core.** The model writes the notes, their lengths and the rests. Rules on top are light: key, register, jump size, and keeping clear of the chords.
- **The lofi feel** comes from a style tag the model was trained with, plus an optional post-processing step (`lofi_style.py`).
- Runs locally on a CPU: Python 3.13 and TensorFlow/Keras, developed on Windows/PowerShell.

The project began from [musikalkemist/generating-melodies-with-rnn-lstm](https://github.com/musikalkemist/generating-melodies-with-rnn-lstm). That first step-based pipeline is still included (see [Legacy](#legacy)).

## How it works

### Encoding and model (`events_prep.py`, `train_events.py`)

- **Each token is an event:** a pitch or a rest, together with its duration. 12 steps = 1 beat and 48 steps = 1 bar (4/4). Durations are snapped to 12 musical values (3, 4, 6, 8, 9, 12, 16, 18, 24, 36, 48 and 96 steps).
- **Inputs per event:** pitch, duration, the position in the bar where the event starts, and the position where the next event starts. Each song also carries a **style tag** taken from its source folder: `lofi`, `anime_only`, `downloaded` or `classical`.
- **Data preparation:**
  - songs are transposed to C major / A minor;
  - they are reduced to a single melody line, the highest note sounding at each moment (a "skyline").
- **Network:**
  - embeddings for style, pitch, duration and the two positions;
  - two LSTM layers of 192 units, each followed by dropout;
  - two softmax outputs, one for the next pitch and one for the next duration.
- **Training:**
  - windows of 96 events, moved 16 events at a time;
  - 10% of the songs in each group are held out, and the best held-out epoch is kept;
  - early stopping;
  - lofi is scarce, so its songs are repeated (`GROUP_REPEATS`). The calmest classical pieces can also be trained with the `lofi` tag (`BORROW_FOR_LOFI`).

All of these settings are at the top of `src/train_events.py`.

### How generation works (`event_generator.py`)

1. **Chords first.** A small chord LSTM (`train_chords.py`) plans one chord per bar from C, Dm, Em, F, G and Am, conditioned on the style. `--chord-safe` steers it toward common chord moves. If no chord model is trained, classic looping progressions are used instead.
2. **Melody over the chords.** The melody model plays over the planned chords:
   - On the beat, chord tones are favoured (`--chord-pull`).
   - Notes stay in key (`--scale-lock`), in range, and within a maximum jump.
   - Repeated notes and long rests are limited.
3. **No chord clashes.** Melody notes that would form a minor 2nd, major 7th or minor 9th with the chord underneath are shortened or moved by up to 4 semitones (`--fix-clashes`, on by default). Notes that already fit are never touched.
4. **A theme that returns.** With `--structure aaba` (the default) or `abab`, a theme (A) comes back throughout the piece, so the melody is recognisable. `--structure free` gives the older, endlessly wandering output.
5. **Best of several candidates.** For each section the model writes `--candidates` (default 8) phrases, and the most tune-like one is kept. The scoring rewards recurring rhythm, chord tones on downbeats, stepwise motion and a resolved ending. The model still writes every note; the score only chooses between its phrases.
6. **Styles.** `--style` picks one style or rotates through a list. `--mix lofi=0.6,anime_only=0.4` blends styles into a single sound.
7. **Output:**
   - a 2-track piano MIDI file (melody and chords);
   - `--piano` picks the General MIDI piano sound (`grand`, `bright`, `electric-grand`, `rhodes`, `chorus-ep`);
   - a `.txt` copy of the melody in the old step format;
   - a short report on the console.

### Lofi post-processing (`lofi_style.py`, optional)

`--amount 0..1` goes from clean anime piano (0) to full lofi (1). This step changes timing, dynamics and sound only; **it never changes pitches**. It works on any generated `.mid` file. The MIDI changes are:

- swing on the off-beat eighths;
- the melody played slightly behind the beat;
- small timing and velocity variation;
- rolled chords;
- sustain pedal every bar.

With `--wav`, it also renders audio. It uses a built-in electric-piano-style synth, or a real piano with `--sf2`, and adds tape wobble, low-pass, saturation, reverb, vinyl crackle and hiss.

## Status and limitations

- **v3** of the melody model is trained and generating music.
- **v4** is in training and not yet evaluated. It uses cleaner lofi data and dropout 0.5.
- **Melody consistency** is still being improved. Pieces can wander, especially with `--structure free`.
- **The lofi data is noisy.** Part of it comes from audio transcription (`youtube_to_midi.py`), which takes every tonal sound in a mix as piano.
- **No formal evaluation.** Quality is judged by ear. The console report and `check_runs.py` compare simple statistics with the training data, but they say nothing about musical quality.

## Setup

```powershell
pip install -r requirements.txt
```

Optional extras:

- **`youtube_to_midi.py`** needs extra packages. The install commands are in its docstring.
- **`lofi_style.py --sf2`** needs `pyfluidsynth` and FluidSynth.

**Run every script from the project root.** All paths in the scripts are relative to the current folder.

## Data (not included)

The training data is **not part of this repository** (see [Data, licensing and ethics](#data-licensing-and-ethics)). The scripts expect this layout:

```
data/
├── downloaded_midis/          anime (style "downloaded")
├── anime/                     anime (style "anime_only"), incl. anime/kenzie/
├── lofi/                      lofi (style "lofi"), incl. lofi/youtube/ from youtube_to_midi.py
├── classical_piano/           classical piano (style "classical")
├── Training_Anime+LOFI_MIDI/  filtered, piano-only copies that are actually trained on
│   └── preprocessed_dataset/  encoded data (events/events_dataset.json for the event model)
├── _not_piano/                songs moved out by audit_piano.py --move
└── _not_melodic/              songs moved out by check_chordiness.py --flag --move
```

## Pipeline

```powershell
python src/add_lofi.py                  # relaxed piano/tempo filter -> data/Training_Anime+LOFI_MIDI
python src/audit_piano.py --move        # every training song must be 100% piano; failures -> data/_not_piano
python src/events_prep.py               # -> .../preprocessed_dataset/events/events_dataset.json
python src/train_events.py              # melody model; Ctrl+C pauses, the same command resumes
python src/train_chords.py              # chord model (about a minute on a CPU)
python src/event_generator.py --style lofi --minutes 3 --out outputs\piece.mid
python src/lofi_style.py outputs\piece.mid --wav outputs\piece.wav   # optional
```

**Model file names.**

- `train_events.py` writes `models/<OUT_NAME>_best.keras`, `<OUT_NAME>.keras`, `<OUT_NAME>_vocab.json` and a resume backup. `OUT_NAME` is set at the top of the file (e.g. `events_v4`).
- It also writes a loss graph and the training history to `logs/`.
- `event_generator.py` automatically uses the newest `models/events_vN_best.keras` with its vocabulary. `--model` and `--vocab` are optional, for picking a specific model.

### Script options

**`add_lofi.py`** is the relaxed filter. Despite its name, it works on any folder.

| Option | Default | What it does |
|---|---|---|
| `--src` | the lofi folder | Folder to scan |
| `--min-piano` | 0.5 | Minimum share of piano notes; only the piano notes are kept |
| `--min-bpm`, `--max-bpm` | 40, 140 | Tempo range |
| `--min-notes` | 40 | Minimum number of notes |
| `--no-quantize` | | Don't snap notes to the 1/12-beat grid |
| `--any-instrument` | | Only for solo-piano folders whose instrument is not labelled as piano |
| `--redo` | | Re-process files already in the training folder |
| `--dry-run` | | Show what would be added |

**`audit_piano.py`** checks every training song against its original source file. Without `--move` it only writes a report.

| Option | Default | What it does |
|---|---|---|
| `--programs` | `0-5` | Allowed GM programs; `0-3` = acoustic pianos only |
| `--min-share` | 1.0 | Required share of piano notes |
| `--trust FOLDER` | `data/anime/kenzie` | Single-instrument files from this folder pass whatever their patch; repeatable |
| `--move` | | Move failing songs to `data/_not_piano` |

**`events_prep.py`** has no options. It prints a table per group: songs, events, note lengths, rest share, on-beat share and average pitch.

**`train_events.py`** settings are constants at the top of the file. The command line can override `--epochs`, `--window`, `--stride` and `--batch`.

**`train_chords.py`**

| Option | Default | What it does |
|---|---|---|
| `--data` | the events dataset | Input dataset |
| `--out` | `models/chords_v1` | Output name; writes `.keras` and `_vocab.json` |
| `--epochs` | 60 | Number of epochs |
| `--min-bars` | 8 | Skip songs shorter than this |

**`event_generator.py`.** The full list is in `python src/event_generator.py --help`.

| Option | Default | What it does |
|---|---|---|
| `--model`, `--vocab` | newest `models/events_vN_best.keras` and its vocabulary | Optional: a specific melody model and vocabulary |
| `--minutes`, `--bpm` | 3, 70 | Length and tempo |
| `--style` | `lofi` | `lofi`, `anime_only`, `downloaded` or `classical`; a comma list rotates every `--style-bars` (16) bars |
| `--mix` | | Blend styles into one sound, e.g. `--mix lofi=0.6,anime_only=0.4` |
| `--structure` | `aaba` | `aaba`, `abab` or `free` |
| `--phrase-bars`, `--candidates` | 4, 8 | Phrase length, and the number of versions written per phrase |
| `--temperature`, `--dur-temperature`, `--top-k` | 0.9, 1.0, 8 | Pitch and rhythm randomness |
| `--min-pitch`, `--max-pitch` | 57, 81 | Melody range |
| `--pitch-center`, `--pitch-spread` | 68, 8 | Gentle pull toward a register |
| `--max-leap` | 9 | Largest jump in semitones |
| `--repeat-penalty` | 0.3 | Discourages repeating the previous pitch |
| `--rest-scale`, `--max-rest-share` | 1.0, 0.30 | Controls how many rests there are |
| `--min-note-seconds`, `--max-hold-beats`, `--max-rest-beats` | 0.2, 4, 1 | Note and rest length limits |
| `--scale-lock` / `--no-scale-lock` | on | Only notes of C major / A minor |
| `--chords` / `--no-chords` | on | Add the chord track |
| `--chords-from` | `auto` | `model` (chord LSTM), `loop`, `melody` (guess from the melody), or `auto` (model if trained, else loop) |
| `--chord-model`, `--chord-vocab` | `models/chords_v1.keras`, `models/chords_v1_vocab.json` | Chord model and vocabulary |
| `--chord-temperature`, `--chord-safe`, `--chord-pull` | 0.9, 0.5, 2.0 | Chord surprise, steering toward common moves, and how strongly the melody favours chord tones |
| `--fix-clashes` / `--no-fix-clashes` | on | Remove melody–chord clashes |
| `--sevenths` / `--no-sevenths` | off | Jazz-style 7th chords where they don't clash |
| `--chord-shift` | 0 | Move chords and bass by this many semitones (e.g. 12) |
| `--piano` | `grand` | `grand`, `bright`, `electric-grand`, `rhodes` or `chorus-ep` |
| `--out` | `ev.mid` | Output file |

**`lofi_style.py`.** Usage: `python src/lofi_style.py IN.mid [options]`.

| Option | Default | What it does |
|---|---|---|
| `--out` | `IN_lofi.mid` | Output MIDI |
| `--amount` | 1.0 | 0 = clean, 1 = full lofi; scales the effects below |
| `--bpm` | unchanged | New tempo |
| `--swing` | 0.58 | Swing amount; 0.5 = straight |
| `--lay-back-ms`, `--humanize-ms` | 18, 8 | Melody delay and random timing |
| `--soften` | 0.8 | Softer, uneven velocities |
| `--no-pedal` | | No sustain pedal |
| `--wav` | | Also render audio |
| `--sf2` | | Use this SoundFont instead of the built-in synth |
| `--muffle-hz`, `--crackle`, `--reverb`, `--wobble` | 4200, 0.5, 0.18, 1.0 | Audio effects |

## Supporting tools

| Script | What it does |
|---|---|
| `src/make_groups.py` | Splits the filtered songs by source folder into style groups. `events_prep.py` imports it |
| `src/pre_process.py` | The original filter and encoder (piano share, tempo, transposition, skyline). `events_prep.py` imports its functions, and it is also the legacy pipeline's first step |
| `src/melody_generator.py` | The legacy step-model generator. `event_generator.py` and `train_chords.py` import its chord helpers (`TRIADS`, `build_progression`, chord picking), so it must stay in `src/` |
| `src/check_chordiness.py` | Measures how chordy each group's top line is: chord stabs and top-line leaps. With `--flag` (dry run) or `--flag --move`, it moves the worst songs to `data/_not_melodic`. Only the lofi group is flagged by default; `--groups` changes this. `--restore` moves the songs back. Nothing is deleted |
| `src/check_grid.py` | Checks that converted MIDI files sit on the beat grid. Options: `--dir` (default `data/lofi/youtube`), `--prefix` |
| `src/youtube_to_midi.py` | Turns lofi audio tracks (from a timestamped YouTube list or `--audio-dir`) into beat-quantised piano MIDI with Spotify's Basic Pitch. It transcribes every tonal sound in the mix as piano, so listen to the results before training on them. See `--help` |
| `src/download_kenzie.py` | Downloads the free MIDI files listed on kenziesmithpiano.com into `data/anime/kenzie`, for personal use only (see below). Options: `--out`, `--delay`, `--limit`, `--dry-run` |
| `src/check_runs.py` | Compares note and rest lengths in the training data with a generated `.txt` file |

> [!WARNING]
> **`download_kenzie.py`:** the source site (kenziesmithpiano.com) prohibits reproducing or redistributing its arrangements without the author's written consent. Use the downloaded files only for private, local training. Do not upload or share them, or anything that contains them, and respect the site's terms.

## Legacy

The first pipeline predicted one 1/12-beat **step** at a time (`60 _ _ _ r _ 64 ...`), so a 144-token window covered only 3 bars. It still runs but is no longer developed:

```
pre_process.py -> old_scripts/train.py -> make_groups.py -> finetune.py -> (blend_models.py) -> melody_generator.py
```

- `old_scripts/train.py` trains the step model.
- `src/finetune.py` fine-tunes the step model on chosen groups.
- `src/blend_models.py` averages the weights of two models of the same shape.
- `Old models/README.md` describes the old models.

## Project docs

- `docs/CHANGELOG.md` records the changes over time.
- `docs/PROJECT_STATE.md` is a snapshot of the pipeline and the dataset.

## Data, licensing and ethics

- **This repository contains code only.** It has no MIDI files, audio, trained models or generated outputs, and they should not be shared. `data/`, `models/`, `Old models/`, `logs/`, `outputs/` and media files are git-ignored.
- **The training data came from mixed sources:**
  - MIDI files I downloaded myself;
  - transcriptions of Creative Commons (CC BY) lofi compilations on YouTube, which require attribution;
  - a piano-arrangement site whose terms prohibit redistribution (see the warning above);
  - MIDI from sample packs.
- **If you use this code, check the terms of any data you train on.** A licence on the code says nothing about the data.
- **The trained models are private research artifacts.** They are derived from this data and are not published.

## Credits

- **Ideas:**
  - the RNN-LSTM melody tutorial by [musikalkemist](https://github.com/musikalkemist/generating-melodies-with-rnn-lstm);
  - separate pitch and duration vocabularies, from the LoFi-music-generator project;
  - a separate chord-progression network, from the "AI to make lofi hip hop" article.
- **Libraries:** TensorFlow/Keras, music21, pretty_midi, mido, NumPy, tqdm, requests, beautifulsoup4, matplotlib.

## License

License: to be decided.
