# Project state — Anime LSTM

Updated: **2026-12-13** (documentation update; see docs/CHANGELOG.md)

## Active pipeline (event model)

All scripts are in `src/`. **Always run them from the project root**: every path in them is relative to the current folder.

```powershell
python src/download_kenzie.py           # optional: Kenzie Smith MIDI -> data/anime/kenzie (report: logs/kenzie_download_report.csv)
python src/add_lofi.py --min-piano 1.0  # relaxed filter, data/lofi -> data/Training_Anime+LOFI_MIDI (report: logs/lofi_filter_report.csv)
python src/audit_piano.py --move        # every training song must be 100% piano; failures -> data/_not_piano (report: logs/piano_audit.csv)
python src/events_prep.py               # -> data/Training_Anime+LOFI_MIDI/preprocessed_dataset/events/events_dataset.json
python src/train_events.py              # -> models/events_v2_best.keras, events_v2.keras, events_v2_vocab.json, events_v2_backup/; logs/events_v2_training.png, events_v2_history.json
python src/event_generator.py --style lofi --minutes 3 --out outputs\name.mid
```

Ctrl+C pauses `train_events.py`, and the same command resumes from the last finished epoch (backup in `models/events_v2_backup/`).

The older step-based pipeline is not part of the active run, but it still works. It consists of `src/pre_process.py`, `old_scripts/train.py`, `src/make_groups.py`, `src/finetune.py`, `src/blend_models.py` and `src/melody_generator.py`. A 0.2-minute test of melody_generator.py with the root `model_mix6_best.keras` succeeded on 2026-12-13. `events_prep.py` imports from `pre_process.py` and `make_groups.py`, and `event_generator.py` imports from `melody_generator.py`, so these files must stay in `src/`.

## Model status

**models/ is empty.** `events_v2_best.keras` does **not** exist yet, and neither does the vocabulary or a resume backup. The old events_v2 run, stopped at epoch 7, is in `_to_delete/`. Run `python src/train_events.py` before `event_generator.py` can be used.

## Dataset (events_dataset.json, written 2026-12-13 01:01)

No saved console output of events_prep.py was found. The table below was recomputed on 2026-12-13 from the existing `events_dataset.json` with events_prep's own `describe()` function. The durations are those of events_prep; train_events.py snaps them further to its 12 `QUANT_DURS`.

| group | songs | events | note med | note p95 | rest % | on-beat % | avg pitch |
|---|---:|---:|---:|---:|---:|---:|---:|
| lofi | 58 | 1,893 | 6 | 30 | 22% | 35% | 70.0 |
| anime_only | 129 | 78,449 | 6 | 28 | 12% | 15% | 68.2 |
| classical | 78 | 83,689 | 4 | 24 | 8% | 15% | 68.2 |
| downloaded | 115 | 50,223 | 9 | 36 | 4% | 19% | 71.2 |

The dataset has 380 songs and 98 pitches (MIDI 17–119). events_prep kept 50 duration tokens. Note lengths are in steps (12 = 1 beat).

The lofi group has only about 33 events per song, against 400–1,000 in the other groups. It is worth checking whether the lofi files are really that short or are being cut during encoding.

The training folder holds 471 MIDI files. All 471 passed the last piano audit (`logs/piano_audit.csv`, 0 failures). 12 earlier failures are in `data/_not_piano/`.

## Root layout

```
.github/                (modernize tooling, not part of the project)
.gitignore
.venv/                  (Python 3.13.7, the environment to use)
_to_delete/             (review pile, see below)
data/                   (git-ignored, see tree below)
docs/                   (CHANGELOG.md, PROJECT_STATE.md)
logs/                   (kenzie_download_report.csv, lofi_filter_report.csv, piano_audit.csv)
model_best.keras        (old step model; copy of "Old models/model_best.keras", used by finetune.py)
model_mix6_best.keras   (old step model; copy of "Old models/model_mix6_best.keras", melody_generator.py default)
models/                 (empty)
Old models/             (11 .keras files + README.md)
old_scripts/            (train.py)
outputs/                (mel_blend50.mid, mel_v1.midi … mel_v13.mid, study_30min.mid, trust30.mid)
README.md
requirements.txt
src/                    (12 scripts + __pycache__/)
tmp/                    (working folders: lofi_repaired/, piano_extracted/, repaired/)
```

**src/**: add_lofi.py, audit_piano.py, blend_models.py, check_runs.py, download_kenzie.py, event_generator.py, events_prep.py, finetune.py, make_groups.py, melody_generator.py, pre_process.py, train_events.py

**_to_delete/**: `__pycache__/`, `events_v2_backup/` (old run, epoch 7), `events_v2_history.json`, `events_v2_training.png`, `events_v2_vocab.json`, `events_vocab.json`, `training_backup/` (old train.py resume state).

## data/ tree (2 levels)

```
data/
├── Training_Anime+LOFI_MIDI/   (1261 files: 471 MIDI + preprocessed_dataset)
│   └── preprocessed_dataset/   (790 files: per-song .txt, file_dataset*.txt, mapping.json, groups/, events/)
├── _not_piano/                 (12 files moved out by audit_piano.py)
├── anime/                      (287 files: 130 direct)
│   └── kenzie/                 (157 files)
├── classical_piano/            (295 files)
│   ├── albeniz/ (14)  bach/ (3)  balakir/ (1)  beeth/ (29)  borodin/ (7)  brahms/ (10)  burgm/ (9)
│   ├── chopin/ (48)  debussy/ (9)  granados/ (3)  grieg/ (16)  haydn/ (21)  liszt/ (16)
│   └── mendelssohn/ (15)  mozart/ (21)  muss/ (8)  schubert/ (29)  schumann/ (24)  tschai/ (12)
├── downloaded_midis/           (1088 files in 189 per-series folders, 3x3-eyes-midis/ … yu-yu-hakusho-midis/)
├── lofi/                       (93 files)
└── maestro-v3.0.0/             (1280 files: 4 direct + 2004/ 2006/ 2008/ 2009/ 2011/ 2013/ 2014/ 2015/ 2017/ 2018/; not used by any script)
```

## Known issues / to do

- Moods, groove patterns and anime chord loops exist only in the old `melody_generator.py`. They are not yet ported to `event_generator.py`.
- Velocity is not modelled. `event_generator.py` sets note volume with a fixed rule: an accent on the beat, slightly louder long notes and random variation.
- The Maestro dataset (`data/maestro-v3.0.0`) is not used: its performances have no beat information, so a beat tracker would be needed first.
- No event model trained yet (models/ is empty).
- The lofi group is very small in events (1,893). Check its encoding (see the dataset note above).
- `.gitignore` contains the old and the new rule set one after the other, including `*.txt`. That rule would ignore any new .txt file; requirements.txt is only safe because it is already tracked.
- `melody_generator.py --help` says `--model-trust` 0 is "the default", but the default is 0.3.

## Import check

From the root: `$env:PYTHONPATH="src"; python -c "import pre_process, make_groups, melody_generator, event_generator, train_events, events_prep, add_lofi, download_kenzie, audit_piano"`. The result is recorded in docs/CHANGELOG.md (2026-12-13, Documentation update).
