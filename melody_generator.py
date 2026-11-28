# -*- coding: utf-8 -*-
"""
melody_generator.py — generates a melody of a chosen length from the trained LSTM,
with a live progress bar, optional key-locking and an automatic chord accompaniment,
and saves it as a .mid file.

Examples:
    python melody_generator.py                        # 3 minutes at 70 BPM
    python melody_generator.py --minutes 10 --bpm 65 --temperature 1.0
    python melody_generator.py --no-chords            # melody only
    python melody_generator.py --no-scale-lock --top-k 0   # raw model output
"""

import argparse
import json
import math
import os
import time
from collections import deque
from collections import Counter
from fractions import Fraction

import music21 as m21
import numpy as np
from tqdm import tqdm

from pre_process import MAPPING_PATH, SEQUENCE_LENGTH

STEPS_PER_QUARTER = 12            # must match preprocessing (time_step = 1/12 quarter note)
BAR_STEPS = 4 * STEPS_PER_QUARTER  # 4/4 bar

# Your data is transposed to C major / A minor, so the "home" scale is C major.
SCALE_PCS = {0, 2, 4, 5, 7, 9, 11}

# diatonic triads in C major: name -> (root pitch class, chord pitch classes)
TRIADS = {
    "C":  (0, (0, 4, 7)),
    "Dm": (2, (2, 5, 9)),
    "Em": (4, (4, 7, 11)),
    "F":  (5, (5, 9, 0)),
    "G":  (7, (7, 11, 2)),
    "Am": (9, (9, 0, 4)),
}
# chord moves that sound natural (bonus added when choosing the next chord)
GOOD_MOVES = {
    "C":  {"F": 1.0, "G": 1.0, "Am": 1.0, "Dm": 0.6, "Em": 0.4},
    "Dm": {"G": 1.5, "C": 0.4},
    "Em": {"Am": 1.0, "F": 1.0},
    "F":  {"G": 1.2, "C": 1.0, "Dm": 0.6},
    "G":  {"C": 1.5, "Am": 1.0},
    "Am": {"F": 1.2, "Dm": 1.0, "G": 0.8},
}


DENSITY_WINDOW = 96        # look back 8 beats when measuring how busy the music is


def update_boost(boost, recent_rate, target, gain=2.0, lo=0.3, hi=4.0):
    """Nudge the onset boost so the share of steps that start a note stays near `target`."""
    return float(min(hi, max(lo, boost * math.exp(gain * (target - recent_rate)))))


class MelodyGenerator:

    def __init__(self, model_path="model.keras", max_hold_beats=4.0,
                 max_rest_beats=2.0, scale_lock=True):
        # TensorFlow is imported HERE (not at the top of the file) on purpose: the quiet-logging
        # settings must be applied before TensorFlow loads, and editors that "organize imports
        # on save" would otherwise move them below it.
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")    # hide TensorFlow info/warning lines
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")   # hide the oneDNN notice
        import tensorflow as tf
        from tensorflow import keras
        tf.get_logger().setLevel("ERROR")                     # hide the "no GPU on Windows" warning

        self.model = keras.models.load_model(model_path)
        # hard limits so the model can't get stuck holding one note / one rest forever
        self.max_hold = int(max_hold_beats * STEPS_PER_QUARTER)
        self.max_rest = int(max_rest_beats * STEPS_PER_QUARTER)

        with open(MAPPING_PATH, "r") as fp:
            self._mappings = json.load(fp)
        self._int_to_symbol = {v: k for k, v in self._mappings.items()}
        self._hold_id = self._mappings["_"]
        self._rest_id = self._mappings["r"]
        # symbols that are not pitches ('_', 'r', '/'), and the pitch symbols themselves
        self._special_ids = [self._hold_id, self._rest_id]
        if "/" in self._mappings:
            self._special_ids.append(self._mappings["/"])
        self._note_ids = np.array([i for s_, i in self._mappings.items()
                                   if s_.lstrip("-").isdigit()])

        # pitch symbols (as ints) and, if scale_lock is on, which of them are in C major / A minor
        self._note_pitches = np.array([int(self._int_to_symbol[i]) for i in self._note_ids])
        if scale_lock:
            self._note_ok = np.array([p % 12 in SCALE_PCS for p in self._note_pitches])
        else:
            self._note_ok = np.ones(len(self._note_ids), dtype=bool)

        self._start_symbols = ["/"] * SEQUENCE_LENGTH
        self.segment_starts = [0]   # melody indices where a new "song" began

        # compiled once, reused every step (much faster than calling the model eagerly)
        self._predict = tf.function(
            lambda x: self.model(x, training=False),
            input_signature=[tf.TensorSpec([1, None], tf.int32)],
        )

    # ------------------------------------------------------------------
    def generate_melody(self, seed, num_steps, max_seq_length, temperature, bpm=70, top_k=8,
                        rhythm_temperature=1.0, onset_boost=1.0, target_density=0.0):
        melody = seed.split()
        context = [self._mappings[s] for s in self._start_symbols + melody]
        start_ctx = [self._mappings[s] for s in self._start_symbols]
        self.segment_starts = [0]

        n_notes = n_rests = n_restarts = 0
        boost = onset_boost                    # adjusted on the fly when target_density > 0
        recent = deque(maxlen=DENSITY_WINDOW)  # 1 = a note started on that step
        last = None            # last symbol emitted ("_" counts as holding the note)
        hold_run = rest_run = 0
        t0 = time.time()
        bar = tqdm(range(num_steps), desc="Generating", unit="step",
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")

        for step in bar:
            context = context[-max_seq_length:]
            batch = np.array(context, dtype=np.int32)[np.newaxis, ...]
            prob = self._predict(batch).numpy()[0]
            out_int = self._sample(prob, last, hold_run, rest_run,
                                   temperature, rhythm_temperature, top_k, boost)
            symbol = self._int_to_symbol[out_int]

            if symbol == "/":
                # model says "song over": start a fresh piece instead of stopping,
                # so the session fills the requested length
                context = list(start_ctx)
                n_restarts += 1
                last, hold_run, rest_run = None, 0, 0
                if melody and self.segment_starts[-1] != len(melody):
                    self.segment_starts.append(len(melody))
                continue

            context.append(out_int)
            melody.append(symbol)

            if symbol == "r":
                n_rests += 1
                rest_run += 1
                hold_run = 0
            elif symbol == "_":
                hold_run += 1
            else:
                n_notes += 1
                hold_run = 1
                rest_run = 0
            last = symbol

            recent.append(1 if symbol not in ("_", "r") else 0)
            if target_density > 0 and len(recent) >= DENSITY_WINDOW // 2:
                boost = update_boost(boost, sum(recent) / len(recent), target_density)

            if step % 10 == 0:
                music_sec = len(melody) / STEPS_PER_QUARTER * 60.0 / bpm
                bar.set_postfix_str(
                    f"music {music_sec:5.1f}s | notes {n_notes} | last {symbol:>3} | "
                    f"density {sum(recent) / max(len(recent), 1):.2f} | boost {boost:.2f}")

        bar.close()
        print(f"Done in {time.time() - t0:.1f}s: {len(melody)} steps, "
              f"{n_notes} notes, {n_rests} rests, "
              f"{100 * melody.count('_') / max(len(melody), 1):.0f}% hold steps, "
              f"{n_restarts} song restarts")
        return melody

    # ------------------------------------------------------------------
    def _sample(self, prob, last, hold_run, rest_run, temperature, rhythm_temperature, top_k,
                onset_boost=1.0):
        """Two-stage sampling.
        Stage 1 (rhythm): choose hold / rest / restart / new-note from the model's own
                          probabilities (rhythm_temperature=1 keeps your data's rhythm).
        Stage 2 (pitch):  if a new note starts, choose its pitch using temperature,
                          top-k and the key lock. These never affect the rhythm."""
        prob = np.asarray(prob, dtype=np.float64)

        # ---- stage 1: kind of event ----
        kinds = np.array([prob[i] for i in self._special_ids] + [prob[self._note_ids].sum()])
        kinds = np.power(kinds + 1e-10, 1.0 / rhythm_temperature)
        kinds[-1] *= onset_boost                 # more (or fewer) new notes; rests untouched
        if last is None or last == "r":
            kinds[0] = 0.0                       # can't hold a note that isn't playing
        if hold_run >= self.max_hold:
            kinds[0] = 0.0                       # held long enough: must change
        if rest_run >= self.max_rest:
            kinds[1] = 0.0                       # silent long enough: must play
        if kinds.sum() <= 0:
            kinds[-1] = 1.0
        kinds /= kinds.sum()
        kind = np.random.choice(len(kinds), p=kinds)
        if kind < len(self._special_ids):
            return self._special_ids[kind]

        # ---- stage 2: which pitch ----
        q = prob[self._note_ids].copy()
        q[~self._note_ok] = 0.0                  # key lock
        if q.sum() <= 1e-12:                     # model gave no weight to any allowed pitch
            q = self._note_ok.astype(np.float64)
        logits = np.log(q + 1e-10) / temperature
        logits[~self._note_ok] = -np.inf
        logits -= logits.max()
        q = np.exp(logits)
        q /= q.sum()
        if top_k and top_k < len(q):
            cutoff = np.sort(q)[-top_k]
            q[q < cutoff] = 0.0
            q /= q.sum()
        return int(self._note_ids[np.random.choice(len(q), p=q)])

    # ------------------------------------------------------------------
    # accompaniment
    # ------------------------------------------------------------------
    @staticmethod
    def _step_pitches(symbols):
        """Pitch sounding at each step (None = silence) for a list of symbols."""
        out, cur = [], None
        for s in symbols:
            if s == "r":
                cur = None
            elif s != "_":
                cur = int(s)
            out.append(cur)
        return out

    @classmethod
    def choose_chords(cls, symbols):
        """One chord name per bar (and per leftover partial bar) for a segment."""
        pitches = cls._step_pitches(symbols)
        chords, prev = [], None
        for b in range(0, len(pitches), BAR_STEPS):
            bar_p = pitches[b:b + BAR_STEPS]
            counts = Counter(p % 12 for p in bar_p if p is not None)
            total = sum(counts.values())
            first = next((p % 12 for p in bar_p[:STEPS_PER_QUARTER] if p is not None), None)

            best, best_score = None, -1.0
            for name, (root, pcs) in TRIADS.items():
                cover = (sum(counts[pc] for pc in pcs) / total) if total else 0.0
                score = cover
                if prev is not None:
                    score += 0.25 * GOOD_MOVES.get(prev, {}).get(name, 0.0)
                    if name == prev:
                        score += 0.10
                if first is not None and first in pcs:
                    score += 0.10
                if first is not None and first == root:
                    score += 0.05
                if not total and prev is None and name == "C":
                    score += 1.0            # silent opening bar -> home chord
                if score > best_score:
                    best, best_score = name, score
            chords.append((best, len(bar_p)))
            prev = best
        return chords

    @staticmethod
    def _voicing(name):
        root, pcs = TRIADS[name]
        bass = 36 + root                                   # low root note
        tones = []
        for pc in pcs:                                     # lowest pitch >= 50 for each chord tone
            p = 50 + ((pc - 50) % 12)
            tones.append(p)
        return bass, sorted(tones)

    # ------------------------------------------------------------------
    def save_melody(self, melody, bpm=70, file_name="mel.mid", chords=True):
        # group symbols into (symbol, length-in-steps) events
        events = []
        for symbol in melody:
            if symbol == "_":
                if events:
                    events[-1][1] += 1
            else:
                events.append([symbol, 1])

        mel_part = m21.stream.Part()
        mel_part.append(m21.instrument.Piano())
        mel_part.append(m21.tempo.MetronomeMark(number=bpm))
        for symbol, steps in events:
            ql = Fraction(steps, STEPS_PER_QUARTER)
            if symbol == "r":
                mel_part.append(m21.note.Rest(quarterLength=ql))
            else:
                n = m21.note.Note(int(symbol), quarterLength=ql)
                n.volume.velocity = 85
                mel_part.append(n)

        score = m21.stream.Score()
        score.insert(0, mel_part)

        if chords:
            chord_part = m21.stream.Part()
            chord_part.append(m21.instrument.Piano())
            starts = sorted(set(self.segment_starts + [len(melody)]))
            names = []
            for a, b in zip(starts[:-1], starts[1:]):
                for name, n_steps in self.choose_chords(melody[a:b]):
                    names.append(name)
                    ql = Fraction(n_steps, STEPS_PER_QUARTER)
                    bass, tones = self._voicing(name)
                    c = m21.chord.Chord([bass] + tones, quarterLength=ql)
                    c.volume.velocity = 50
                    chord_part.append(c)
            score.insert(0, chord_part)
            print("Chord progression (first 16 bars):", " ".join(names[:16]))

        score.write("midi", file_name)
        print(f"Saved {len(events)} melody events"
              f"{' + chords' if chords else ''} to {file_name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.keras")
    ap.add_argument("--minutes", type=float, default=3.0, help="length of music to generate")
    ap.add_argument("--bpm", type=int, default=70)
    ap.add_argument("--temperature", type=float, default=0.9,
                    help="pitch randomness (lower = safer notes). Does not change the rhythm.")
    ap.add_argument("--onset-boost", type=float, default=1.0,
                    help="multiplies the chance a new note starts. 1.0 = model's own rhythm; "
                         "2.0 = about twice as many notes. Rests are not affected.")
    ap.add_argument("--target-density", type=float, default=0.0,
                    help="keep the share of steps that start a note near this value by adjusting the "
                         "boost automatically (your data: 0.13). 0 = off, use fixed --onset-boost")
    ap.add_argument("--rhythm-temperature", type=float, default=1.0,
                    help="leave at 1.0: values above 1 also inflate rests (use --onset-boost instead)")
    ap.add_argument("--top-k", type=int, default=8, help="pick new notes only among the k likeliest pitches (0 = off)")
    ap.add_argument("--seed", default="", help="optional seed symbols, e.g. '60 _ _ 64'")
    ap.add_argument("--max-hold-beats", type=float, default=3.0, help="longest a single note may be held")
    ap.add_argument("--max-rest-beats", type=float, default=1.5, help="longest silence allowed")
    ap.add_argument("--scale-lock", action=argparse.BooleanOptionalAction, default=True,
                    help="block notes outside C major / A minor")
    ap.add_argument("--chords", action=argparse.BooleanOptionalAction, default=True,
                    help="add a chord accompaniment under the melody")
    ap.add_argument("--out", default="mel.mid")
    args = ap.parse_args()

    num_steps = int(args.minutes * args.bpm * STEPS_PER_QUARTER)
    print(f"Generating {args.minutes} min at {args.bpm} BPM = {num_steps} steps")

    mg = MelodyGenerator(args.model, args.max_hold_beats, args.max_rest_beats, args.scale_lock)
    melody = mg.generate_melody(args.seed, num_steps, SEQUENCE_LENGTH,
                                args.temperature, args.bpm, args.top_k, args.rhythm_temperature,
                                args.onset_boost, args.target_density)
    mg.save_melody(melody, args.bpm, args.out, args.chords)
    with open(args.out + ".txt", "w") as fp:
        fp.write(" ".join(melody))
