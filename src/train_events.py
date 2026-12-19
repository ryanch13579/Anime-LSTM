# -*- coding: utf-8 -*-
"""
train_events.py - trains the NEW model on note events (pitch + duration), from scratch.

What is different from train.py:
  * every token is a whole note or rest, so 96 events cover 10+ bars (the old model saw 3 bars)
  * four inputs per event: pitch, duration, position in the bar (where the note starts) and
    position where the NEXT event will start. That gives the model a built-in sense of the beat.
  * two outputs: the next pitch and the next duration (separate small vocabularies, like the
    LoFi-music-generator project found works best)
  * songs are held out for validation (10% per group), the best epoch is kept automatically
  * lofi songs are repeated in training (it is only ~1% of the music) - edit GROUP_REPEATS
  * after every epoch it redraws logs/<OUT_NAME>_training.png (loss curves) and keeps its history in logs/<OUT_NAME>_history.json
  * pause / resume works: press Ctrl+C any time (graph + best model are saved), run it again and it continues (models/<OUT_NAME>_backup)

v2 changes: note lengths are snapped to ~12 musical values (less timing noise to memorise), every song
carries a STYLE tag (its group), so the generator can ask for "lofi" or "anime_only" instead of an
average of everything, and the network is smaller/more regularised (the first run overfitted after 6 epochs).

Run:   python events_prep.py        (once, the old events_dataset.json is fine)
       python train_events.py
Result (in the models/ folder): <OUT_NAME>_best.keras, <OUT_NAME>.keras and <OUT_NAME>_vocab.json
(OUT_NAME is set below, e.g. events_v4; event_generator.py picks the newest events_vN_best.keras)
"""

import argparse
import glob
import json
import os

import numpy as np

# ============================================================
# SETTINGS
# ============================================================
# times each group's TRAINING songs are repeated (0 = leave out)
GROUP_REPEATS = {"anime_only": 2, "downloaded": 1, "lofi": 3, "classical": 1}
WINDOW = 96            # events the model reads at once
# how far the window moves; smaller = more (overlapping) training data
STRIDE = 16
EMB_PITCH, EMB_DUR, EMB_POS = 48, 16, 8
UNITS = [192, 192]     # two LSTM layers
DROPOUT = 0.5
EMB_STYLE = 8
# note lengths (steps) the model may use; 12 = 1 beat
QUANT_DURS = [3, 4, 6, 8, 9, 12, 16, 18, 24, 36, 48, 96]
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 60
# how many slow, sparse CLASSICAL pieces are also shown to the model as "lofi" (0 = off)
BORROW_FOR_LOFI = 30
# times those borrowed pieces are repeated (real lofi songs use GROUP_REPEATS["lofi"])
BORROW_REPEAT = 2
PATIENCE = 6           # stop when held-out loss has not improved for this many epochs
VAL_FRACTION = 0.1
SEED = 0
BAR = 48               # steps per bar (4/4, 12 steps per beat)
OUT_NAME = "events_v4"
MODEL_DIR = "models"   # model, vocabulary and the pause/resume backup live here
LOG_DIR = "logs"       # loss graph and history live here
# id 0 of the pitch and duration vocabularies = "start of song" / padding
BOS = 0
REST = 1               # pitch id 1 = rest; pitch ids 2.. = the MIDI pitches in the data


def find_dataset():
    paths = glob.glob(os.path.join(
        "**", "events", "events_dataset.json"), recursive=True)
    if not paths:
        raise SystemExit(
            "events_dataset.json not found. Run events_prep.py first.")
    return paths[0]


def song_arrays(events, pitch_id, dur_id):
    """Event list -> arrays (pitch ids, duration ids, start position, next start position)."""
    p = np.array([pitch_id[x[0]] for x in events], dtype=np.int32)
    d = np.array([dur_id[x[1]] for x in events], dtype=np.int32)
    steps = np.array([x[1] for x in events], dtype=np.int64)
    start = np.concatenate([[0], np.cumsum(steps)[:-1]])
    pos = (start % BAR).astype(np.int32)
    npos = ((start + steps) % BAR).astype(np.int32)
    return p, d, pos, npos


def windows(songs, pitch_id, dur_id, window, stride):
    """All training windows. Short songs are padded on the left with 'start' events."""
    xs = {k: [] for k in ("pitch", "dur", "pos", "npos", "style")}
    ys_p, ys_d = [], []
    for sid, ev in songs:
        p, d, pos, npos = song_arrays(ev, pitch_id, dur_id)
        # a few start events before every song
        pad = 4
        p = np.concatenate([np.full(pad, BOS, np.int32), p])
        d = np.concatenate([np.full(pad, BOS, np.int32), d])
        pos = np.concatenate([np.zeros(pad, np.int32), pos])
        npos = np.concatenate([np.zeros(pad, np.int32), npos])
        n = len(p)
        # short song: filler AFTER the end (loss is masked there)
        if n < window + 1:
            # the model never learns from it, and it cannot change
            k = window + 1 - n
            # what it predicted earlier in the song (it only looks back)
            fill = np.full(k, BOS, np.int32)
            p, d = np.concatenate([p, fill]), np.concatenate([d, fill])
            pos, npos = np.concatenate([pos, np.zeros(k, np.int32)]), np.concatenate([
                npos, np.zeros(k, np.int32)])
            n = len(p)
        for s in range(0, n - window, stride):
            sl = slice(s, s + window)
            nx = slice(s + 1, s + window + 1)
            xs["pitch"].append(p[sl])
            xs["dur"].append(d[sl])
            xs["pos"].append(pos[sl])
            xs["npos"].append(npos[sl])
            xs["style"].append(np.full(window, sid, np.int32))
            ys_p.append(p[nx])
            ys_d.append(d[nx])
        # make sure the end of the song is covered
        last = n - window - 1
        if last > 0 and last % stride:
            sl = slice(last, last + window)
            nx = slice(last + 1, last + window + 1)
            xs["pitch"].append(p[sl])
            xs["dur"].append(d[sl])
            xs["pos"].append(pos[sl])
            xs["npos"].append(npos[sl])
            xs["style"].append(np.full(window, sid, np.int32))
            ys_p.append(p[nx])
            ys_d.append(d[nx])
    x = {k: np.stack(v).astype(np.int32) for k, v in xs.items()}
    y_p, y_d = np.stack(ys_p).astype(np.int32), np.stack(ys_d).astype(np.int32)
    return x, {"pitch_out": y_p, "dur_out": y_d}


def build_model(keras, n_pitch, n_dur, n_style):
    L = keras.layers
    i_p = keras.Input((None,), dtype="int32", name="pitch")
    i_d = keras.Input((None,), dtype="int32", name="dur")
    i_s = keras.Input((None,), dtype="int32", name="pos")
    i_n = keras.Input((None,), dtype="int32", name="npos")
    i_t = keras.Input((None,), dtype="int32", name="style")
    x = L.Concatenate()([
        L.Embedding(n_style, EMB_STYLE)(i_t),
        L.Embedding(n_pitch, EMB_PITCH)(i_p), L.Embedding(n_dur, EMB_DUR)(i_d),
        L.Embedding(BAR, EMB_POS)(i_s), L.Embedding(BAR, EMB_POS)(i_n)])
    for u in UNITS:
        x = L.LSTM(u, return_sequences=True)(x)
        x = L.Dropout(DROPOUT)(x)
    out_p = L.Dense(n_pitch, activation="softmax", name="pitch_out")(x)
    out_d = L.Dense(n_dur, activation="softmax", name="dur_out")(x)
    model = keras.Model({"pitch": i_p, "dur": i_d, "pos": i_s, "npos": i_n, "style": i_t},
                        {"pitch_out": out_p, "dur_out": out_d})
    model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE, clipnorm=1.0),
                  loss={"pitch_out": "sparse_categorical_crossentropy", "dur_out": "sparse_categorical_crossentropy"})
    return model


class LossGraph:
    """Keras callback: after every epoch, redraw <OUT_NAME>_training.png and save <OUT_NAME>_history.json.
    The history survives pause/resume (it is reloaded from the json file)."""

    def __init__(self, keras, png=None, hist=None):
        png = png or os.path.join(LOG_DIR, f"{OUT_NAME}_training.png")
        hist = hist or os.path.join(LOG_DIR, f"{OUT_NAME}_history.json")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        self.png, self.hist_path = png, hist
        self.hist = {}
        if os.path.exists(hist):
            try:
                with open(hist) as fp:
                    self.hist = json.load(fp)
            except Exception:
                self.hist = {}
        outer = self

        class _CB(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                outer.hist[str(epoch + 1)] = {k: float(v)
                                              for k, v in (logs or {}).items()}
                outer.save_and_plot()
        self.callback = _CB()

    def save_and_plot(self):
        # write to a temp file first, so an
        tmp = self.hist_path + ".tmp"
        # interrupt can never leave a broken json
        with open(tmp, "w") as fp:
            json.dump(self.hist, fp)
        os.replace(tmp, self.hist_path)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            if not getattr(self, "_warned", False):
                print("\n(For the loss graph run:  pip install matplotlib)")
                self._warned = True
            return
        eps = sorted(int(e) for e in self.hist)
        def get(k): return [self.hist[str(e)].get(k) for e in eps]
        panels = [("Total loss", "loss", "val_loss"),
                  ("Pitch loss", "pitch_out_loss", "val_pitch_out_loss"),
                  ("Duration loss", "dur_out_loss", "val_dur_out_loss")]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, (title, tr, va) in zip(axes, panels):
            ax.plot(eps, get(tr), marker="o", ms=3, label="train")
            vv = get(va)
            ax.plot(eps, vv, marker="o", ms=3, label="held-out")
            clean = [(e, v) for e, v in zip(eps, vv) if v is not None]
            if clean:
                be, bv = min(clean, key=lambda x: x[1])
                ax.scatter([be], [bv], s=90, facecolors="none",
                           edgecolors="red", zorder=5)
                ax.annotate(f"best {bv:.3f} (epoch {be})", (be, bv), textcoords="offset points",
                            xytext=(8, 10), fontsize=8, color="red")
            ax.set_title(title)
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.suptitle(
            "Event model training (train line keeps falling but held-out rises = overfitting)", fontsize=10)
        fig.tight_layout()
        tmp_png = self.png + ".tmp.png"
        fig.savefig(tmp_png, dpi=110)
        plt.close(fig)
        os.replace(tmp_png, self.png)


def main():
    global EPOCHS, WINDOW, STRIDE, BATCH_SIZE
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    args = ap.parse_args()
    EPOCHS, WINDOW, STRIDE, BATCH_SIZE = args.epochs, args.window, args.stride, args.batch

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    from tensorflow import keras  # imported here so the settings above come first

    os.makedirs(MODEL_DIR, exist_ok=True)
    path = find_dataset()
    with open(path) as fp:
        data = json.load(fp)
    pitches = data["pitches"]
    durations = list(QUANT_DURS)
    qarr = np.array(durations)
    def snap(d): return int(qarr[np.argmin(np.abs(qarr - d))])
    styles = list(data["groups"].keys())
    style_id = {g: i for i, g in enumerate(styles)}
    for g in data["groups"]:
        data["groups"][g] = [[[p, snap(d)] for p, d in s]
                             for s in data["groups"][g]]
    pitch_id = {"/": BOS, "r": REST}
    for k, p in enumerate(pitches):
        pitch_id[str(p)] = k + 2
    dur_id = {0: BOS}
    for k, d in enumerate(durations):
        dur_id[d] = k + 1

    rng = np.random.default_rng(SEED)
    train, val = [], []

    # Real lofi is scarce. Optionally borrow the calmest classical pieces (events per beat no higher than
    # most of your lofi songs) and train them with the "lofi" style tag. They leave the classical group.
    borrowed = []
    if BORROW_FOR_LOFI and data["groups"].get("lofi") and data["groups"].get("classical"):
        def dens(ev): return len(ev) / max(sum(d for _, d in ev) / 12.0, 1.0)
        limit = float(np.percentile([dens(e)
                      for e in data["groups"]["lofi"]], 75))
        cands = sorted((e for e in data["groups"]["classical"] if dens(
            e) <= limit), key=dens)[:BORROW_FOR_LOFI]
        taken = {id(e) for e in cands}
        data["groups"]["classical"] = [
            e for e in data["groups"]["classical"] if id(e) not in taken]
        borrowed = cands
        print(
            f"  borrowed {len(borrowed)} calm classical pieces as extra lofi (density <= {limit:.2f} events/beat)")
    for g, songs in data["groups"].items():
        rep = GROUP_REPEATS.get(g, 0)
        if rep <= 0 or not songs:
            print(f"  group {g}: {len(songs)} songs - not used")
            continue
        idx = list(rng.permutation(len(songs)))
        n_val = max(1, int(round(VAL_FRACTION * len(songs)))
                    ) if len(songs) > 1 else 0
        val += [(style_id[g], songs[i]) for i in idx[:n_val]]
        tr = [(style_id[g], songs[i]) for i in idx[n_val:]]
        train += tr * rep
        print(f"  group {g}: {len(tr)} train songs x{rep}, {n_val} held out")
    if borrowed:
        idx = list(rng.permutation(len(borrowed)))
        n_val = max(1, int(round(VAL_FRACTION * len(borrowed)))
                    ) if len(borrowed) > 1 else 0
        val += [(style_id["lofi"], borrowed[i]) for i in idx[:n_val]]
        train += [(style_id["lofi"], borrowed[i])
                  for i in idx[n_val:]] * BORROW_REPEAT
        print(
            f"  borrowed: {len(borrowed) - n_val} train songs x{BORROW_REPEAT} (as lofi), {n_val} held out")
    if not train or not val:
        raise SystemExit(
            "Not enough songs. Check GROUP_REPEATS against the group names in events_prep's table.")
    rng.shuffle(train)

    x_tr, y_tr = windows(train, pitch_id, dur_id, WINDOW, STRIDE)
    x_va, y_va = windows(val, pitch_id, dur_id, WINDOW, WINDOW)
    # do not learn from "start of song" targets (padding)
    w_tr = {k: (v != BOS).astype("float32") for k, v in y_tr.items()}
    w_va = {k: (v != BOS).astype("float32") for k, v in y_va.items()}
    print(f"\nWindows: {len(x_tr['pitch']):,} train, {len(x_va['pitch']):,} validation "
          f"({WINDOW} events each). Pitch vocab {len(pitches) + 2}, duration vocab {len(durations) + 1}.")

    model = build_model(keras, len(pitches) + 2,
                        len(durations) + 1, len(styles))
    model.summary(print_fn=lambda s: None)
    print(f"Model has {model.count_params():,} parameters.\n")

    with open(os.path.join(MODEL_DIR, f"{OUT_NAME}_vocab.json"), "w") as fp:
        json.dump({"pitches": pitches, "durations": durations,
                  "styles": styles, "window": WINDOW, "bar": BAR}, fp)

    graph = LossGraph(keras)
    callbacks = [
        graph.callback,
        keras.callbacks.BackupAndRestore(os.path.join(
            # Ctrl+C, run again = continues
            MODEL_DIR, f"{OUT_NAME}_backup")),
        keras.callbacks.ModelCheckpoint(os.path.join(
            MODEL_DIR, f"{OUT_NAME}_best.keras"), monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
    ]
    try:
        model.fit(x_tr, y_tr, sample_weight=w_tr, validation_data=(x_va, y_va, w_va),
                  epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks)
    except KeyboardInterrupt:
        # Ctrl+C: keep everything finished so far, draw the graph, and exit cleanly
        print("\n\nInterrupted (Ctrl+C).")
        try:
            graph.save_and_plot()
        except KeyboardInterrupt:
            pass
        print(
            f"Saved: {LOG_DIR}/{OUT_NAME}_training.png (graph up to the last finished epoch) and the history next to it.")
        best_path = os.path.join(MODEL_DIR, f"{OUT_NAME}_best.keras")
        if os.path.exists(best_path):
            print(
                f"The best model so far is {best_path} - you can already generate with it.")
        print(
            "Run  python train_events.py  again to continue from the last finished epoch.")
        return
    graph.save_and_plot()
    model.save(os.path.join(MODEL_DIR, f"{OUT_NAME}.keras"))
    res = model.evaluate(x_va, y_va, sample_weight=w_va,
                         batch_size=BATCH_SIZE, verbose=0, return_dict=True)
    print(
        f"\nHeld-out loss {res['loss']:.3f} (pitch {res['pitch_out_loss']:.3f}, duration {res['dur_out_loss']:.3f}).")
    print(f"Saved in {MODEL_DIR}/: {OUT_NAME}_best.keras (best epoch), {OUT_NAME}.keras, {OUT_NAME}_vocab.json\nLoss graph: {LOG_DIR}/{OUT_NAME}_training.png")


if __name__ == "__main__":
    main()
