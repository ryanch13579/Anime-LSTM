# Old models

Every model here is an LSTM that predicts the next 1/12-beat step of a melody
(Embedding 64 → LSTM 256 → Dropout 0.2 → Dense softmax, 144-step / 3-bar memory).
They all share the same `mapping.json` from preprocessing. **Never regenerate or edit
that file, or these models stop working.** Written 2026-11-29.

Current models (in the main folder, not here): `model_mix5_best.keras` (default, lofi x5 + anime),
`model_mix6_best.keras` (lofi x3 + anime, slightly more anime and fewer rests).

## Models

| File                                                   | What it is                                                                                     | How it was made                                                                             | Notes                                                                                                                                                                                                                        |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model_best.keras`                                     | **Base model.** Trained on everything: anime, downloaded_midis, lofi, classical (~1.56M steps) | `train.py`, max 30 epochs, batch 128, stride 12, lr 1e-3. Saved at the best _training_ loss | Starting point for every other model. Keep it. Real-data stats: 81% holds, 6% rests, median note 6 steps                                                                                                                     |
| `model_lofi_best.keras`                                | Base model fine-tuned on **lofi only** (47 train / 5 held-out songs)                           | `finetune.py` with `GROUPS = ["lofi"]`, lr 1e-4, embedding frozen, up to 10 epochs          | Held-out loss 0.3722 → 0.3580 (about 4% better). More rests and sparse, calm; used as one half of the blend. **(verify)** this is the copy of that run                                                                       |
| `model_anime_ft.keras`                                 | Base model fine-tuned on **anime_only + lofi** with no repeat weighting                        | `finetune.py` with `GROUPS = ["anime_only", "lofi"]` (91 train / 10 held-out songs)         | Held-out loss 1.1361 → 1.1276 (under 1% better), overfit after epoch 1. Basically the base model. Not worth using. **(verify)**                                                                                              |
| `model_finetuned_best.keras` / `model_finetuned.keras` | Whatever the **old `finetune.py`** wrote last (that script always overwrote these names)       | Old script, before `OUT_NAME` existed                                                       | Probably the same as `model_anime_ft` (the last run with the old script). **(verify)** by file date, and delete if you don't need it. `_best` is the best epoch, the other is the final epoch                                |
| `model_blend50.keras`                                  | 50/50 **weight average** of `model_best` and `model_lofi_best`                                 | `blend_models.py model_best.keras model_lofi_best.keras 0.5 model_blend50.keras`            | Generated with the standard flags: holds 80%, rests 10%, 19% repeated pitches, median note 6. Slightly too many rests. Other blends tried: 0.3 (29% repeats, too repetitive), 0.7 (12% repeats, density controller strained) |

## What I learned

- Lofi is tiny (52 songs, ~11k steps, ~1% of the data), so fine-tuning on a mix without
  repeating lofi did almost nothing. Repeating lofi songs in training (x5) gave the best result:
  held-out loss 0.5176 → 0.4862 for `model_mix5`.
- Loss is the number to watch, not accuracy. Accuracy is about 90% from predicting "hold".
- Held-out sets are only 5–10 songs, so differences under about 0.01 in loss are noise. Pick by ear.
- Anime-only fine-tuning barely helped because the
