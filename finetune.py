# -*- coding: utf-8 -*-
"""
finetune.py — transfer learning: take the model you already trained on EVERYTHING and
continue training it on just one style (e.g. lofi + anime), gently.

Run make_groups.py first. Then:   python finetune.py
Result: <OUT_NAME>_best.keras (use it with: --model model_mix_best.keras)

Why it holds out some songs: a fine-tune set is small, so it is easy to overfit. The
held-out loss tells you which epoch to stop at, and the script prints the held-out loss
BEFORE fine-tuning too, so you can see directly whether it helped.
"""

import glob
import json
import os

import numpy as np

from pre_process import MAPPING_PATH, PREPROCESSED_DATASET_PATH, SEQUENCE_LENGTH

# ============================================================
# SETTINGS
# ============================================================
BASE_MODEL = "model_best.keras"       # the model you trained on everything
# which styles to fine-tune on (see make_groups.py), and how many times each group's TRAINING
# songs are repeated. Lofi is tiny (about 1% of the music), so give it a big repeat to get a
# real mix. Total steps per epoch rise with the repeats, so training takes longer.
GROUP_REPEATS = {"lofi": 3, "anime_only": 1}
# saves <OUT_NAME>_best.keras and <OUT_NAME>.keras
OUT_NAME = "model_mix6"
# much lower than the original 1e-3: gentle nudge
LEARNING_RATE = 1e-4
EPOCHS = 10                           # early stopping usually ends it sooner
BATCH_SIZE = 128
# smaller than in train.py: the fine-tune set is smaller
STRIDE = 6
VAL_FRACTION = 0.1                    # share of songs held out for validation
FREEZE_EMBEDDING = True               # keep the note representation; adapt the LSTM
SEED = 0

SONG_DELIMITER = " " + "/ " * SEQUENCE_LENGTH


def load_songs(groups):
    songs = []          # list of (group, text)
    for g in groups:
        files = sorted(glob.glob(os.path.join(
            PREPROCESSED_DATASET_PATH, "groups", g, "*.txt")))
        if not files:
            raise FileNotFoundError(
                f"No songs for group '{g}'. Run make_groups.py first.")
        for f in files:
            with open(f) as fp:
                songs.append((g, fp.read()))
    return songs


def to_windows(songs, mapping, stride):
    ids = np.array([mapping[t]
                   for t in SONG_DELIMITER.join(songs).split()], dtype=np.int32)
    if len(ids) <= SEQUENCE_LENGTH + 1:
        raise ValueError(
            "Not enough music in this split to make a training window.")
    w = np.lib.stride_tricks.sliding_window_view(
        ids, SEQUENCE_LENGTH + 1)[::stride]
    w = np.ascontiguousarray(w)
    return w[:, :-1], w[:, -1]


def main():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    from tensorflow import (
        keras,  # imported here so the settings above always come first
    )

    with open(MAPPING_PATH) as fp:
        mapping = json.load(fp)

    songs = load_songs(list(GROUP_REPEATS))
    rng = np.random.default_rng(SEED)
    # hold out songs per group, so every style is represented in validation
    train_songs, val_songs = [], []
    for g in GROUP_REPEATS:
        idx = [i for i, (gg, _) in enumerate(songs) if gg == g]
        idx = list(rng.permutation(idx))
        n_val = max(1, int(round(VAL_FRACTION * len(idx))))
        val_songs += [songs[i][1] for i in idx[:n_val]]
        # repeat only the training songs (never the held-out ones)
        train_songs += [songs[i][1] for i in idx[n_val:]] * GROUP_REPEATS[g]
    rng.shuffle(train_songs)
    print(f"Fine-tuning on {GROUP_REPEATS}: {len(train_songs)} train songs (with repeats), "
          f"{len(val_songs)} held-out songs")

    x_tr, y_tr = to_windows(train_songs, mapping, STRIDE)
    x_va, y_va = to_windows(val_songs, mapping, 12)
    print(f"Windows: {len(x_tr):,} train, {len(x_va):,} validation")

    model = keras.models.load_model(BASE_MODEL)
    if model.output_shape[-1] != len(mapping):
        raise ValueError(f"{BASE_MODEL} has {model.output_shape[-1]} outputs but mapping.json has "
                         f"{len(mapping)} symbols. Use the mapping the model was trained with.")
    if FREEZE_EMBEDDING:
        for layer in model.layers:
            if isinstance(layer, keras.layers.Embedding):
                layer.trainable = False
    model.compile(loss="sparse_categorical_crossentropy",
                  optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  metrics=["accuracy"])

    before = model.evaluate(x_va, y_va, batch_size=BATCH_SIZE, verbose=0)
    print(f"\nHeld-out loss BEFORE fine-tuning: {before[0]:.4f}")

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            f"{OUT_NAME}_best.keras", monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True),
    ]
    model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=EPOCHS,
              batch_size=BATCH_SIZE, callbacks=callbacks)

    after = model.evaluate(x_va, y_va, batch_size=BATCH_SIZE, verbose=0)
    print(
        f"\nHeld-out loss: {before[0]:.4f} before  ->  {after[0]:.4f} after fine-tuning")
    print("Lower is better. If it did not drop, fine-tuning did not help on this style.")
    model.save(f"{OUT_NAME}.keras")
    print(f"Saved {OUT_NAME}_best.keras and {OUT_NAME}.keras")


if __name__ == "__main__":
    main()
