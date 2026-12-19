# Project state — Anime LSTM

Updated: **2026-12-15**. See README.md for how everything works and docs/CHANGELOG.md for history.

## Active pipeline (event model)

Run every script from the project root.

```powershell
python src/add_lofi.py                  # relaxed piano/tempo filter -> data/Training_Anime+LOFI_MIDI
python src/audit_piano.py --move        # 100% piano check; failures -> data/_not_piano
python src/check_chordiness.py          # optional: report chordy/noisy songs; --flag --move takes them out
python src/events_prep.py               # -> .../preprocessed_dataset/events/events_dataset.json
python src/train_events.py              # -> models/<OUT_NAME>_best.keras, _vocab.json, _backup/; logs/<OUT_NAME>_*
python src/train_chords.py              # -> models/chords_v1.keras, chords_v1_vocab.json
python src/event_generator.py --style lofi --minutes 3 --out outputs\name.mid
python src/lofi_style.py outputs\name.mid --amount 0.7 --wav outputs\name.wav   # optional
```

Optional data sources: `src/download_kenzie.py` (anime arrangements, private use only) and `src/youtube_to_midi.py` (CC BY lofi audio -> MIDI in `data/lofi/youtube`, checked with `src/check_grid.py`).

## Model status

- **events_v2:** older event model, kept in `models/`.
- **events_v3:** trained and in use for generation.
- **events_v4:** training, not yet evaluated. Uses cleaner lofi data, `GROUP_REPEATS["lofi"]` = 3 and dropout 0.5.
- **chords_v1:** chord LSTM used by `event_generator.py --chords-from auto/model`.
- **Old models:** the step models of the legacy pipeline are in `Old models/` and the project root (`model_best.keras`, `model_mix6_best.keras`).

None of the models, data or outputs are in git.

## Known issues / to do

- Melody consistency is still being improved. The theme structure (`--structure aaba`) and best-of-N phrases help, but pieces can still wander.
- The transcribed lofi data (`youtube_to_midi.py`) is noisy: every tonal sound in a mix becomes "piano".
- There is no formal evaluation; quality is judged by ear.
- Velocity is not modelled. `event_generator.py` sets note volume with a fixed rule, and `lofi_style.py` adds variation.
- Moods and groove patterns exist only in the legacy `melody_generator.py`.
- `melody_generator.py --help` says `--model-trust` 0 is "the default", but the default is 0.3.
- `data/maestro-v3.0.0` is not used: its performances have no beat grid.

## Dependencies between scripts

- `events_prep.py` imports from `pre_process.py` and `make_groups.py`.
- `event_generator.py` and `train_chords.py` import from `melody_generator.py`.
- `train_chords.py` imports from `event_generator.py`.

Keep all of these files in `src/`.
