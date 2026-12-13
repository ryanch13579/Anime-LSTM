# Changelog

- 2026-12-13 — Created PROJECT_STATE.md and CHANGELOG.md — Phase 1 snapshot of the project before tidy-up; changelog records every file change from now on.

## 2026-12-13 — Project tidy-up (Phase 2)

### Moves
- train.py -> old_scripts/train.py (superseded by train_events.py; not imported by anything)
- Results/mel_blend50.mid -> outputs/mel_blend50.mid (generated music)
- Results/mel_v1.midi -> outputs/mel_v1.midi (generated music)
- Results/mel_v2.midi -> outputs/mel_v2.midi (generated music)
- Results/mel_v3.mid -> outputs/mel_v3.mid (generated music)
- Results/mel_v4.mid -> outputs/mel_v4.mid (generated music)
- Results/mel_v5.mid -> outputs/mel_v5.mid (generated music)
- Results/mel_v6.mid -> outputs/mel_v6.mid (generated music)
- Results/mel_v7.mid -> outputs/mel_v7.mid (generated music)
- Results/mel_v8.midi -> outputs/mel_v8.midi (generated music)
- Results/mel_v9.midi -> outputs/mel_v9.midi (generated music)
- Results/mel_v10.mid -> outputs/mel_v10.mid (generated music)
- Results/mel_v11.mid -> outputs/mel_v11.mid (generated music)
- Results/mel_v12.mid -> outputs/mel_v12.mid (generated music)
- Results/mel_v13.mid -> outputs/mel_v13.mid (generated music)
- Results/study_30min.mid -> outputs/study_30min.mid (generated music)
- Results/trust30.mid -> outputs/trust30.mid (generated music)
- Results/ (empty folder) -> _to_delete/Results/ (empty after the moves above; note: done as `rmdir Results` + creating an empty `_to_delete/Results/`, so the empty folder itself was removed rather than moved)
- events_history.json -> logs/events_history.json (first events run; no longer read by train_events.py)
- events_training.png -> logs/events_training.png (first events run training graph)
- kenzie_download_report.csv -> logs/kenzie_download_report.csv (report from download_kenzie.py)
- lofi_filter_report.csv -> logs/lofi_filter_report.csv (report from add_lofi.py)
- __pycache__/ -> _to_delete/__pycache__/ (Python bytecode cache, regenerated automatically)
- tmp/piano_extracted/* (743 files) -> _to_delete/tmp/piano_extracted/ (scratch output of pre_process.py, regenerated on each run; tmp/ subfolders kept because the scripts use them)

### Now in _to_delete/ (746 files, 8.2 MB — review, then delete yourself)
- _to_delete/__pycache__/ (3 .pyc files: make_groups, melody_generator, pre_process)
- _to_delete/tmp/piano_extracted/ (743 extracted piano MIDI files)
- _to_delete/Results/ (empty folder)

### Skipped / left as is
- events_v2_history.json, events_v2_training.png — kept in root: train_events.py reloads the history from the root on resume.
- model_mix6_best.keras, model_best.keras — still in "Old models"/, not moved to root (no answer given; .keras files not touched). melody_generator.py's default `--model model_mix6_best.keras` will not find it from the root.
- events_v2_best.keras, events_v2.keras — do not exist anywhere in the project; event_generator.py's default `--model events_v2_best.keras` will fail until training saves one.
- .venv-1/ — second 1.9 GB virtual environment, left in place (no answer given).
- tmp/repaired/, tmp/lofi_repaired/ — already empty; kept as working folders.

### Side effect
- __pycache__/ recreated in root by the post-tidy import check (`python -c "import pre_process, ..."`) — normal Python behaviour.
- 2026-12-13 — Rewrote PROJECT_STATE.md — post-tidy tree, Active pipeline section and import-check result.
- 2026-12-13 — Moved .venv-1/ -> _to_delete/.venv-1/ — duplicate 1.9 GB virtual environment (same Python 3.13.7 as .venv/); user asked for it to be deleted. .venv/ is the one to use.
- 2026-12-13 — Updated PROJECT_STATE.md — root layout reflects .venv-1/ moved to _to_delete/.

## 2026-12-13 — Second tidy-up

Note: the earlier _to_delete/ folder (746 files + .venv-1/) was no longer on disk at the start of this run; _to_delete/ was created again.

### Moves
- events_vocab.json -> _to_delete/events_vocab.json (first events run's vocabulary, replaced by events_v2_vocab.json; not used by any script)
- training_backup/ -> _to_delete/training_backup/ (resume state of the old train.py, finished at epoch 30)
- model.keras -> Old models/model.keras (SHA-256 260daaa9… matches no file in "Old models/", so it was kept as a separate model)

### Skipped / held back
- Steps 1–2 (create models/; move events_v2_backup/, events_v2_vocab.json into models/; move events_v2_history.json, events_v2_training.png into logs/) — NOT done. train_events.py, event_generator.py, add_lofi.py and download_kenzie.py on disk (last modified 2026-12-12) still use root paths and never mention models/ or logs/. Moving events_v2_backup/ would make train_events.py restart from epoch 1 instead of resuming at epoch 7. models/ was not created.
- events_v2.keras, events_v2_best.keras — do not exist.
- Stray *.csv in root — none found.
- model_mix6_best.keras — already in the root, byte-identical (SHA-256) to "Old models/model_mix6_best.keras", so nothing was copied.

### Checks
- Import check (8 modules, .venv) — passed, exit code 0.
- Rewrote PROJECT_STATE.md.

## 2026-12-13 — Third tidy-up (code out of the root)

### Moves
- pre_process.py -> src/pre_process.py
- make_groups.py -> src/make_groups.py
- melody_generator.py -> src/melody_generator.py
- event_generator.py -> src/event_generator.py
- events_prep.py -> src/events_prep.py
- train_events.py -> src/train_events.py
- add_lofi.py -> src/add_lofi.py
- download_kenzie.py -> src/download_kenzie.py
- finetune.py -> src/finetune.py
- blend_models.py -> src/blend_models.py
- check_runs.py -> src/check_runs.py
  (all 11 together: they import each other; no script uses __file__ or sys.path, all paths are relative to the working directory, so they must be run from the project root)
- CHANGELOG.md -> docs/CHANGELOG.md
- PROJECT_STATE.md -> docs/PROJECT_STATE.md
- __pycache__/ -> _to_delete/__pycache__/ (8 .pyc files, regenerated automatically; a new one now appears in src/)

### Edits
- README.md — 13 run commands changed from `python <name>.py` to `python src/<name>.py` (lines 48, 50–52, 64–69, 72, 167, 255). Nothing else changed. Line 49 `python train.py` left as is: train.py is in old_scripts/, not src/.
- docs/PROJECT_STATE.md — run commands changed to `python src/<name>.py`, then rewritten with the new tree.

### Not done
- models/ does not exist (not created in the second tidy-up), so there was nothing to leave in place there.

### Checks
- `PYTHONPATH=src python -c "import pre_process, make_groups, melody_generator, event_generator, train_events, events_prep, add_lofi, download_kenzie"` from the root (.venv) — passed, exit code 0.

## 2026-12-13 — Retire old events_v2 run, create models/

### Moves
- events_v2_backup/ -> _to_delete/events_v2_backup/ (resume state of the old events_v2 run, epoch 7; training restarts from scratch)
- events_v2_vocab.json -> _to_delete/events_v2_vocab.json (old run)
- events_v2_history.json -> _to_delete/events_v2_history.json (old run)
- events_v2_training.png -> _to_delete/events_v2_training.png (old run)

### Created
- models/ (empty)

### Edits
- docs/PROJECT_STATE.md — models, vocab and resume backup documented in models/, graphs, history and reports in logs/; src/audit_piano.py added to the pipeline between add_lofi/download_kenzie and events_prep; tree updated.

### Note
- src/train_events.py, src/event_generator.py, src/add_lofi.py and src/download_kenzie.py are still the 2026-12-12 versions and write to the root, not models/ or logs/. Only src/audit_piano.py (new) uses logs/. Flagged in PROJECT_STATE.md.

## 2026-12-13 — Documentation update

No .py file, data/, models/ or .keras file was changed.

### Edits
- README.md — rewritten for the current project:
  - what it is: an event-based piano study-music generator, piano only;
  - the folder layout;
  - the run order of the active pipeline, with notes per script;
  - "How the model works";
  - a table of every event_generator.py option, with defaults from the file;
  - the older step pipeline, condensed (moods, groove, anime loops, --model-trust, where its models are);
  - credits and licences.
  The stale parts were removed: `Results/` (now outputs/), `python train.py` (now old_scripts/train.py), `training_backup/` and the old option tables.
- requirements.txt — added requests==2.34.2, beautifulsoup4==4.15.0 and matplotlib==3.11.2. These are imported by download_kenzie.py and train_events.py but were missing; the versions are the ones installed in .venv. The existing pins are unchanged.
- docs/PROJECT_STATE.md — rewritten:
  - active pipeline and model status (models/ is empty; events_v2_best.keras does not exist);
  - dataset table, recomputed from events_dataset.json;
  - current root and data/ trees, with maestro-v3.0.0/ and _not_piano/ added and the logs/ files corrected;
  - a known issues / to do list.
- docs/CHANGELOG.md — this entry.

### Checks
- `PYTHONPATH=src` import of pre_process, make_groups, melody_generator, event_generator, train_events, events_prep, add_lofi, download_kenzie and audit_piano:
  - .venv Python 3.13.7: passed, exit code 0;
  - the system `python` on PATH: failed, `No module named 'tqdm'`.
- `python src/melody_generator.py --minutes 0.2` (.venv), output written to a temporary folder outside the project: ran and saved a MIDI file. This confirms the old pipeline still generates with the root model_mix6_best.keras.
