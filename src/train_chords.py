"""
Train a small chord-progression LSTM on YOUR songs (idea from the "AI to make lofi hip hop" article:
one little network only predicts the next chord).  The melody model then plays OVER those chords, so
melody and harmony are planned together instead of the chords being guessed after the fact.

It reads data/.../events/events_dataset.json (made by events_prep.py), works out one chord per bar for every
song with the same chord-picker the generator uses (C, Dm, Em, F, G, Am - your data is already in C major /
A minor, so these are the same as Roman numerals I ii iii IV V vi), and learns "which chord follows these
last 8 chords in this style".  Takes about a minute on a CPU.

    python src/train_chords.py
    -> models/chords_v1.keras, models/chords_v1_vocab.json
"""
from melody_generator import TRIADS, MelodyGenerator
from event_generator import EventGenerator
import argparse
import json
import os
import random
from collections import Counter

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


CHORDS = list(TRIADS)          # C Dm Em F G Am
SEQ = 8                        # how many past bars the network sees
BOS = len(CHORDS)


def default_data():
    try:
        from pre_process import PREPROCESSED_DATASET_PATH
        return os.path.join(PREPROCESSED_DATASET_PATH, "events", "events_dataset.json")
    except Exception:
        return os.path.join("data", "preprocessed", "events", "events_dataset.json")


def song_chords(song):
    steps = EventGenerator.to_steps([(p, int(d)) for p, d in song])
    return [CHORDS.index(name) for name, n in MelodyGenerator.choose_chords(steps) if n >= 24]


def windows(seqs, sid):
    X, S, Y = [], [], []
    for sq in seqs:
        padded = [BOS] * SEQ + sq
        for i in range(len(sq)):
            X.append(padded[i:i + SEQ])
            Y.append(sq[i])
            S.append([sid] * SEQ)
    return X, S, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=default_data())
    ap.add_argument("--out", default="models/chords_v1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--min-bars", type=int, default=8)
    a = ap.parse_args()

    from tensorflow import keras
    with open(a.data) as fp:
        groups = json.load(fp)["groups"]
    styles = list(groups)
    rng = random.Random(0)
    tr = [[], [], []]
    va = [[], [], []]
    counts = Counter()
    for sid, g in enumerate(styles):
        seqs = [song_chords(s) for s in groups[g]]
        seqs = [s for s in seqs if len(s) >= a.min_bars]
        rng.shuffle(seqs)
        cut = max(1, len(seqs) // 10)
        for dst, part in ((va, seqs[:cut]), (tr, seqs[cut:])):
            X, S, Y = windows(part, sid)
            dst[0] += X
            dst[1] += S
            dst[2] += Y
        counts.update(c for s in seqs for c in s)
        print(f"{g:<12}{len(seqs):>5} songs usable")
    print("chord usage:", ", ".join(
        f"{CHORDS[c]} {n}" for c, n in counts.most_common()))
    Xt, St, Yt = (np.array(v, dtype="int32") for v in tr)
    Xv, Sv, Yv = (np.array(v, dtype="int32") for v in va)
    print(f"{len(Yt)} training bars, {len(Yv)} validation bars")

    ci = keras.Input((SEQ,), dtype="int32", name="chords")
    si = keras.Input((SEQ,), dtype="int32", name="style")
    x = keras.layers.Concatenate()([keras.layers.Embedding(len(CHORDS) + 1, 12)(ci),
                                    keras.layers.Embedding(len(styles), 4)(si)])
    x = keras.layers.LSTM(64)(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(len(CHORDS), activation="softmax")(x)
    model = keras.Model([ci, si], out)
    model.compile(keras.optimizers.Adam(2e-3),
                  "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit({"chords": Xt, "style": St}, Yt, validation_data=({"chords": Xv, "style": Sv}, Yv),
              epochs=a.epochs, batch_size=64, verbose=2,
              callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])

    # honest baseline: always guess the most common chord
    base = np.mean(Yv == counts.most_common(1)[0][0])
    acc = model.evaluate({"chords": Xv, "style": Sv}, Yv, verbose=0)[1]
    print(
        f"\nnext-chord accuracy {acc:.0%}  (always guessing the most common chord: {base:.0%})")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model.save(a.out + ".keras")
    with open(a.out + "_vocab.json", "w") as fp:
        json.dump({"chords": CHORDS, "styles": styles, "seq": SEQ}, fp)
    print(f"Saved {a.out}.keras and {a.out}_vocab.json")


if __name__ == "__main__":
    main()
