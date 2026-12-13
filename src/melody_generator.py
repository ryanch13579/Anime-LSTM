# -*- coding: utf-8 -*-
"""
melody_generator.py — generates a melody of a chosen length from the trained LSTM,
with a live progress bar, optional key-locking and an automatic chord accompaniment,
and saves it as a .mid file.

Examples:
    python melody_generator.py                        # 30 min, tuned defaults (mix6 model, model-trust 0.3)
    python melody_generator.py --minutes 10 --bpm 65 --temperature 1.0
    python melody_generator.py --no-chords            # melody only
    python melody_generator.py --no-scale-lock --top-k 0   # raw model output
"""

import argparse
import json
import math
import os
import random
import time
from collections import Counter, deque
from fractions import Fraction

import music21 as m21
import numpy as np
from tqdm import tqdm

from pre_process import MAPPING_PATH, SEQUENCE_LENGTH

# must match preprocessing (time_step = 1/12 quarter note)
STEPS_PER_QUARTER = 12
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


# 7th added to each triad for a warmer, lofi sound (pitch class)
SEVENTH = {"C": 11, "Dm": 0, "Em": 2, "F": 4, "G": 5, "Am": 7}

# common looping 4-chord progressions (all diatonic to C major / A minor)
PROGRESSIONS = [
    ["C", "Am", "F", "G"],
    ["Am", "F", "C", "G"],
    ["Dm", "G", "C", "Am"],
    ["F", "G", "Em", "Am"],
    ["C", "G", "Am", "F"],
    ["Am", "Dm", "G", "C"],
    ["F", "C", "G", "Am"],
    ["C", "Em", "F", "G"],
    ["Dm", "Em", "F", "G"],
    ["Am", "G", "F", "Em"],
]


def build_progression(n_bars, rng, anime=0.0):
    """A chord per bar: pick a loop (sometimes a classic anime loop), play it, then a different one."""
    bars, prev = [], None
    while len(bars) < n_bars:
        pool = ANIME_PROGS if rng.random() < anime else PROGRESSIONS
        choices = [p for p in pool if p is not prev] or pool
        prev = rng.choice(choices)
        bars += prev * (2 if len(prev) == 4 else 1)
    return bars[:n_bars]


# bar rhythms: the steps (0..47, 12 = one beat) where melody notes like to start.
GROOVES = [
    [0, 12, 24, 36],              # steady quarter notes
    [0, 12, 18, 24, 36],          # an eighth pickup into beat 3
    [0, 6, 12, 24, 30, 36],       # eighths on beats 1 and 3
    [0, 18, 24, 36, 42],          # long-short feel
    [0, 12, 24, 30, 36],
    [0, 6, 12, 18, 24, 36],
]


def build_groove(n_bars, rng):
    """One rhythm per bar: pick a pattern and repeat it for 4 bars, then a different one."""
    bars, prev = [], None
    while len(bars) < n_bars:
        choices = [g for g in GROOVES if g is not prev]
        prev = rng.choice(choices)
        bars += [prev] * 4
    return bars[:n_bars]


DENSITY_WINDOW = 96        # look back 8 beats when measuring how busy the music is


# rhythm patterns grouped by how busy they are (used when --variation is on)
GROOVE_TIERS = [
    [[0, 12, 24, 36], [0, 18, 24, 36], [0, 12, 24]],                          # calm
    [[0, 12, 18, 24, 36], [0, 12, 24, 30, 36],
        [0, 18, 24, 36, 42]],          # medium
    [[0, 6, 12, 24, 30, 36], [0, 6, 12, 18, 24, 36]
     ],                          # lively
    [[0, 6, 12, 18, 24, 30, 36, 42], [0, 12, 18, 24,
                                      30, 36, 42]],            # running eighths
]


def build_energy(n_points, rng):
    """A slowly changing 'energy' level, one value per 4 bars: mostly calm, with some lively
    stretches. The music follows it smoothly (it is interpolated, never switched)."""
    pts = [0.25]
    for _ in range(n_points - 1):
        prev = pts[-1]
        if prev > 0.6 and rng.random() < 0.6:
            nxt = rng.uniform(0.1, 0.4)             # relax after a lively part
        elif rng.random() < 0.25:
            nxt = rng.uniform(0.6, 0.95)            # build into a lively part
        else:
            nxt = prev + rng.uniform(-0.3, 0.25)
        # limit how fast it can rise or fall
        nxt = min(prev + 0.3, max(prev - 0.35, nxt))
        pts.append(min(1.0, max(0.05, nxt)))
    return pts


def build_groove_from_energy(n_bars, pts, rng):
    """Per 4-bar group, pick a rhythm pattern whose busyness matches the energy there."""
    bars, prev = [], None
    for k in range(n_bars // 4 + 1):
        e = pts[min(k, len(pts) - 1)]
        tier = GROOVE_TIERS[0 if e < 0.3 else 1 if e <
                            0.55 else 2 if e < 0.8 else 3]
        choices = [g for g in tier if g is not prev] or tier
        prev = rng.choice(choices)
        bars += [prev] * 4
    return bars[:n_bars]


# ---------------------------------------------------------------------------
# moods. Your data is all in C major / A minor, so each mood is a different "home" inside it
# (C = bright, A = sad, D = dreamy, F = warm, G = playful, E = tense): its own chord loops,
# the notes the melody leans on, register, busyness and volume.
# pcs: pitch class -> how strongly the melody leans on it; shift: semitones; dens/vel/energy:
# multipliers / offsets for note density, volume and the --variation energy.
# ---------------------------------------------------------------------------
MOODS = {
    "happy":     dict(progs=[["C", "F", "G", "C"], ["C", "G", "F", "G"], ["C", "Am", "F", "G"],
                             ["F", "C", "G", "C"], ["C", "Em", "F", "G"]],
                      pcs={0: 1.0, 4: 1.0, 7: 1.0}, shift=2, dens=1.15, vel=5, energy=0.10),
    "playful":   dict(progs=[["G", "F", "C", "G"], ["C", "G", "F", "C"], ["G", "Am", "F", "G"]],
                      pcs={7: 1.2, 11: 1.0, 2: 1.0}, shift=3, dens=1.25, vel=4, energy=0.25),
    "calm":      dict(progs=[["C", "F", "C", "G"], ["F", "C", "F", "C"], ["C", "Am", "Dm", "G"]],
                      pcs={0: 1.0, 4: 1.0, 7: 1.0}, shift=-1, dens=0.75, vel=-6, energy=-0.20),
    "dreamy":    dict(progs=[["Dm", "G", "C", "C"], ["Dm", "Em", "Dm", "G"], ["Dm", "G", "Am", "F"]],
                      pcs={2: 1.2, 5: 1.0, 9: 1.0, 0: 0.6}, shift=0, dens=0.9, vel=-3, energy=-0.10),
    "nostalgic": dict(progs=[["F", "G", "Am", "Am"], ["F", "C", "F", "G"], ["F", "Em", "Dm", "C"]],
                      pcs={5: 1.2, 9: 1.0, 0: 1.0}, shift=1, dens=0.9, vel=-1, energy=-0.05),
    "mixed":     dict(progs=[["Dm", "G", "C", "Am"], ["F", "G", "Em", "Am"], ["Am", "F", "C", "G"],
                             ["C", "G", "Am", "F"], ["Am", "Dm", "G", "C"]],
                      pcs={}, shift=0, dens=1.0, vel=0, energy=0.0),
    "tense":     dict(progs=[["Em", "F", "Em", "Dm"], ["Em", "F", "Dm", "Em"], ["Em", "Dm", "F", "Em"]],
                      pcs={4: 1.2, 7: 1.0, 11: 1.0}, shift=-1, dens=0.95, vel=0, energy=0.05),
    "sad":       dict(progs=[["Am", "Dm", "Em", "Am"], ["Am", "G", "F", "Em"], ["Dm", "Em", "F", "Am"],
                             ["Am", "F", "G", "Am"], ["Dm", "G", "Am", "Am"]],
                      pcs={9: 1.3, 0: 1.0, 4: 1.0}, shift=-2, dens=0.85, vel=-5, energy=-0.10),
}
# chord loops that are everywhere in anime / J-pop (all diatonic to C major / A minor)
ANIME_PROGS = [
    # the "royal road" (IV-V-iii-vi)
    ["F", "G", "Em", "Am"],
    # vi-IV-V-I (the "Komuro" loop)
    ["Am", "F", "G", "C"],
    ["C", "G", "Am", "Em", "F", "C", "F", "G"],       # Canon-style, 8 bars
    ["F", "G", "Am", "G"],
    # climbing IV-V-vi-style rise
    ["Dm", "Em", "F", "G"],
]

# which moods may follow which (similar moods are neighbours, so changes are never a shock)
MOOD_NEXT = {
    "sad": ["nostalgic", "tense", "mixed"],
    "nostalgic": ["sad", "dreamy", "mixed", "calm", "calm"],
    "dreamy": ["nostalgic", "mixed", "calm", "tense"],
    "mixed": ["sad", "nostalgic", "dreamy", "calm", "happy", "happy", "tense"],
    "calm": ["nostalgic", "dreamy", "mixed", "happy", "happy"],
    "happy": ["calm", "mixed", "playful", "playful"],
    "playful": ["happy", "happy", "mixed", "calm"],
    "tense": ["sad", "dreamy", "mixed"],
}


def build_mood_path(n_sections, rng):
    """One mood per 8 bars. Each section stays or moves to a neighbouring mood."""
    path = ["mixed"]
    for _ in range(n_sections - 1):
        path.append(path[-1] if rng.random() <
                    0.25 else rng.choice(MOOD_NEXT[path[-1]]))
    return path


# an ordered tour through every mood (each step is an allowed move), for --mood-demo
MOOD_DEMO = ["sad", "nostalgic", "dreamy",
             "calm", "happy", "playful", "mixed", "tense"]


def build_progression_mood(n_bars, path, rng, anime=0.0, section_bars=8):
    """Per section: a loop from that section's mood (or, with chance `anime`, a classic anime loop)."""
    bars, prev = [], None
    for k in range(n_bars // section_bars + 1):
        mood = path[min(k, len(path) - 1)]
        pool = ANIME_PROGS if (
            mood != "tense" and rng.random() < anime) else MOODS[mood]["progs"]
        choices = [p for p in pool if p is not prev] or pool
        prev = rng.choice(choices)
        bars += (prev * (section_bars // len(prev) + 1))[:section_bars]
    return bars[:n_bars]


def _mood_vec(name):
    v = np.zeros(12)
    for pc, w in MOODS[name]["pcs"].items():
        v[pc] = w
    return v


def update_boost(boost, recent_rate, target, gain=2.0, lo=0.3, hi=4.0):
    """Nudge the onset boost so the share of steps that start a note stays near `target`."""
    return float(min(hi, max(lo, boost * math.exp(gain * (target - recent_rate)))))


class MelodyGenerator:

    def __init__(self, model_path="model.keras", max_hold_beats=4.0,
                 max_rest_beats=2.0, scale_lock=True, min_pitch=60, max_pitch=None):
        # TensorFlow is imported HERE (not at the top of the file) on purpose: the quiet-logging
        # settings must be applied before TensorFlow loads, and editors that "organize imports
        # on save" would otherwise move them below it.
        # hide TensorFlow info/warning lines
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        # hide the oneDNN notice
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        import tensorflow as tf
        from tensorflow import keras
        # hide the "no GPU on Windows" warning
        tf.get_logger().setLevel("ERROR")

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
        self._note_pitches = np.array(
            [int(self._int_to_symbol[i]) for i in self._note_ids])
        if scale_lock:
            self._note_ok = np.array(
                [p % 12 in SCALE_PCS for p in self._note_pitches])
        else:
            self._note_ok = np.ones(len(self._note_ids), dtype=bool)

        # keep the melody above the accompaniment (chords live below middle C = 60)
        if (self._note_pitches >= min_pitch).any():
            self._note_ok &= self._note_pitches >= min_pitch
        # optional ceiling so the melody does not drift into the thin, tinkly top register
        if max_pitch is not None and (self._note_ok & (self._note_pitches <= max_pitch)).any():
            self._note_ok &= self._note_pitches <= max_pitch

        self._start_symbols = ["/"] * SEQUENCE_LENGTH
        self.segment_starts = [0]   # melody indices where a new "song" began

        # compiled once, reused every step (much faster than calling the model eagerly)
        self._predict = tf.function(
            lambda x: self.model(x, training=False),
            input_signature=[tf.TensorSpec([1, None], tf.int32)],
        )

    # ------------------------------------------------------------------
    def generate_melody(self, seed, num_steps, max_seq_length, temperature, bpm=70, top_k=8,
                        rhythm_temperature=1.0, onset_boost=1.0, target_density=0.0,
                        repeat_penalty=1.0, min_note_steps=1, min_rest_steps=1,
                        pitch_center=None, pitch_spread=5.0, max_leap=0, step_bias=0.0,
                        beat_snap=0.0, rest_scale=1.0, harmony="progression", chord_pull=3.0, bar_lock=True, groove=0.0, variation=0.0, mood=0.0, anime=0.0, mood_bars=16, mood_demo=False):
        self._rest_scale = rest_scale
        self._groove = groove
        rng_v = random.Random()
        n_bars_total = num_steps // BAR_STEPS + 8
        # variation: a slow energy curve decides how busy / adventurous each stretch is
        self._energy_pts = build_energy(
            n_bars_total // 4 + 3, rng_v) if variation > 0 else None
        self._variation = variation
        self._cur_energy = None
        self._last_interval = 0
        if groove > 0 and self._energy_pts is not None:
            self._groove_bars = build_groove_from_energy(
                n_bars_total, self._energy_pts, rng_v)
        else:
            self._groove_bars = (build_groove(num_steps // BAR_STEPS + 4, random.Random())
                                 if groove > 0 else None)
        self._bar_lock = bar_lock
        self._chord_pull = chord_pull
        # chord-first harmony: decide the chord of every bar up front, then steer the melody to it
        n_bars = num_steps // BAR_STEPS + 4
        self._mood_bars = mood_bars
        n_sections = n_bars // mood_bars + 3
        if mood > 0 and mood_demo:
            self._mood_pts = (
                MOOD_DEMO * (n_sections // len(MOOD_DEMO) + 1))[:n_sections]
        else:
            self._mood_pts = build_mood_path(
                n_sections, random.Random()) if mood > 0 else None
        self._mood = mood
        self._cur_mood = None
        if harmony != "progression":
            self._chord_names = None
        elif self._mood_pts is not None:
            self._chord_names = build_progression_mood(
                n_bars, self._mood_pts, random.Random(), anime, mood_bars)
        else:
            self._chord_names = build_progression(
                n_bars, random.Random(), anime)
        self._pitch_center, self._pitch_spread = pitch_center, pitch_spread
        self._max_leap, self._step_bias, self._beat_snap = max_leap, step_bias, beat_snap
        melody = seed.split()
        context = [self._mappings[s] for s in self._start_symbols + melody]
        start_ctx = [self._mappings[s] for s in self._start_symbols]
        self.segment_starts = [0]

        n_notes = n_rests = n_restarts = n_repeats = 0
        pitch_sum = leap_sum = n_leaps = 0
        # most recent pitch played (for the repeat penalty)
        last_pitch = None
        boost = onset_boost                    # adjusted on the fly when target_density > 0
        # 1 = a note started on that step
        recent = deque(maxlen=DENSITY_WINDOW)
        # last symbol emitted ("_" counts as holding the note)
        last = None
        hold_run = rest_run = 0
        t0 = time.time()
        bar = tqdm(range(num_steps), desc="Generating", unit="step",
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")

        for step in bar:
            context = context[-max_seq_length:]
            batch = np.array(context, dtype=np.int32)[np.newaxis, ...]
            prob = self._predict(batch).numpy()[0]
            self._cur_energy = self._energy_at(
                len(melody) - self.segment_starts[-1])
            self._cur_mood = self._mood_at(
                len(melody) - self.segment_starts[-1])
            if self._cur_mood is not None and self._cur_energy is not None:
                self._cur_energy = min(
                    1.0, max(0.0, self._cur_energy + self._cur_mood["energy"]))
            out_int = self._sample(prob, last, hold_run, rest_run,
                                   temperature, rhythm_temperature, top_k, boost,
                                   last_pitch, repeat_penalty, min_note_steps, min_rest_steps,
                                   len(melody) - self.segment_starts[-1],
                                   self._chord_pcs_at(len(melody) - self.segment_starts[-1]))
            symbol = self._int_to_symbol[out_int]

            if symbol == "/":
                # model says "song over": start a fresh piece instead of stopping,
                # so the session fills the requested length
                context = list(start_ctx)
                n_restarts += 1
                last, hold_run, rest_run = None, 0, 0
                self._last_interval = 0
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
                if int(symbol) == last_pitch:
                    n_repeats += 1
                if last_pitch is not None:
                    leap_sum += abs(int(symbol) - last_pitch)
                    n_leaps += 1
                    self._last_interval = int(symbol) - last_pitch
                pitch_sum += int(symbol)
                last_pitch = int(symbol)
            last = symbol

            recent.append(1 if symbol not in ("_", "r") else 0)
            if target_density > 0 and len(recent) >= DENSITY_WINDOW // 2:
                tgt = target_density
                if self._cur_energy is not None:      # lively stretches are allowed to be busier
                    tgt = target_density * (0.7 + 0.9 * self._cur_energy)
                if self._cur_mood is not None:        # happy = a bit busier, sad = a bit sparser
                    tgt *= self._cur_mood["dens"]
                boost = update_boost(boost, sum(recent) / len(recent), tgt)

            if step % 10 == 0:
                music_sec = len(melody) / STEPS_PER_QUARTER * 60.0 / bpm
                bar.set_postfix_str(
                    f"music {music_sec:5.1f}s | notes {n_notes} | last {symbol:>3} | "
                    f"density {sum(recent) / max(len(recent), 1):.2f} | boost {boost:.2f}")

        bar.close()
        print(f"Done in {time.time() - t0:.1f}s: {len(melody)} steps, "
              f"{n_notes} notes, {n_rests} rests, "
              f"{100 * melody.count('_') / max(len(melody), 1):.0f}% hold steps, "
              f"{n_restarts} song restarts, "
              f"{100 * n_repeats / max(n_notes, 1):.0f}% of notes repeat the previous pitch")
        if self._mood_pts is not None:
            n_sec = max(1, -(-len(melody) // (self._mood_bars * BAR_STEPS)))
            secs = self._mood_pts[:n_sec]
            sec_len = self._mood_bars * 4 * 60.0 / \
                bpm              # seconds per mood section
            print(
                f"Mood timeline (a new mood section every {self._mood_bars} bars = {sec_len:.0f}s):")
            line = []
            for k, name in enumerate(secs):
                t = int(k * sec_len)
                line.append(f"{t // 60}:{t % 60:02d} {name}")
            print("  " + "  ->  ".join(line))
        print(f"Average pitch {pitch_sum / max(n_notes, 1):.1f}, "
              f"average jump between notes {leap_sum / max(n_leaps, 1):.1f} semitones")
        return melody

    # ------------------------------------------------------------------
    def _sample(self, prob, last, hold_run, rest_run, temperature, rhythm_temperature, top_k,
                onset_boost=1.0, last_pitch=None, repeat_penalty=1.0,
                min_note_steps=1, min_rest_steps=1, pos=0, chord_pcs=None):
        """Two-stage sampling.
        Stage 1 (rhythm): choose hold / rest / restart / new-note from the model's own
                          probabilities (rhythm_temperature=1 keeps your data's rhythm).
        Stage 2 (pitch):  if a new note starts, choose its pitch using temperature,
                          top-k and the key lock. These never affect the rhythm."""
        prob = np.asarray(prob, dtype=np.float64)

        # ---- stage 1: kind of event ----
        # minimum lengths: a note (or rest) that has just started must keep going for a few steps
        # (1 step = 1/12 beat is only ~70 ms at 70 BPM, which sounds like a click, not a note)
        in_note = last is not None and last != "r"
        if in_note and hold_run < min_note_steps:
            return self._hold_id
        if last == "r" and rest_run < min_rest_steps:
            return self._rest_id

        kinds = np.array([prob[i] for i in self._special_ids] +
                         [prob[self._note_ids].sum()])
        kinds = np.power(kinds + 1e-10, 1.0 / rhythm_temperature)
        # more (or fewer) new notes; rests untouched
        kinds[-1] *= onset_boost
        kinds[1] *= self._rest_scale             # < 1 = fewer rests
        snap = self._beat_snap
        if self._groove_bars is not None and self._groove > 0:
            # steady groove: new notes start where this bar's rhythm pattern says
            pat = self._groove_bars[min(
                pos // BAR_STEPS, len(self._groove_bars) - 1)]
            off = pos % BAR_STEPS
            w = 1.0 if off in pat else (0.12 if off % 6 == 0 else 0.02)
            snap = self._groove
        elif snap > 0:
            if pos % 12 == 0:
                w = 1.0
            elif pos % 6 == 0:
                w = 0.6
            elif pos % 3 == 0:
                w = 0.15
            else:
                w = 0.03
        if snap > 0:
            # the mass taken from off-pattern starts goes to "keep going" so rests do not inflate
            if self._groove_bars is not None and self._groove > 0:
                # strict: off-pattern starts become very rare
                f = w ** (3.0 * snap)
            else:
                f = (1.0 - snap) + snap * w
            moved = kinds[-1] * (1.0 - f)
            kinds[-1] -= moved
            kinds[0 if in_note else 1] += moved
        if hold_run >= self.max_hold:
            # held long enough: must change
            kinds[0] = 0.0
        if self._bar_lock and chord_pcs is not None and pos % BAR_STEPS == 0 and pos > 0:
            # a new bar = a new chord. A note that does not fit it must stop here (no clash held
            # across the bar line), and new notes are a bit more likely on beat 1 of the bar.
            if in_note and last_pitch is not None and (last_pitch % 12) not in chord_pcs:
                kinds[0] = 0.0
            kinds[-1] *= 1.5
        if rest_run >= self.max_rest:
            # silent long enough: must play
            kinds[1] = 0.0
        if kinds.sum() <= 0:
            kinds[-1] = 1.0
        kinds /= kinds.sum()
        kind = np.random.choice(len(kinds), p=kinds)
        if kind < len(self._special_ids):
            return self._special_ids[kind]

        # ---- stage 2: which pitch ----
        q = prob[self._note_ids].copy()
        q[~self._note_ok] = 0.0                  # key lock
        if last_pitch is not None and repeat_penalty != 1.0:
            # discourage the same pitch again
            q[self._note_pitches == last_pitch] *= repeat_penalty
        if chord_pcs is not None and self._chord_pull > 1.0:
            # notes of the current chord (and its 7th) are favoured, most strongly on the beat
            tone = np.isin(self._note_pitches % 12, chord_pcs)
            on_beat = pos % 12 == 0
            half = pos % 6 == 0
            pull = self._chord_pull if on_beat else (1 + 0.6 * (self._chord_pull - 1) if half
                                                     else 1 + 0.3 * (self._chord_pull - 1))
            q = np.where(tone, q * pull, q)
        e = self._cur_energy
        center, spread = self._pitch_center, self._pitch_spread
        max_leap, step_bias = self._max_leap, self._step_bias
        if e is not None:
            # energy shapes the melody: lively = wider range, bigger allowed jumps, more runs
            if center is not None:
                center = center + 4.0 * (e - 0.4)
            spread = spread * (0.9 + 0.4 * e)
            max_leap = int(round(5 + 5 * e))
            step_bias = 1.5 - 0.9 * e
        mood_now = self._cur_mood
        if mood_now is not None:
            pcs = self._note_pitches % 12
            if center is not None:
                # happy higher, sad lower
                center = center + mood_now["shift"]
            # lean on this mood's home notes
            q = q * (1.0 + 0.8 * mood_now["pcw"][pcs])
        if center is not None:                   # soft pull toward a comfortable register
            q *= np.exp(-0.5 * ((self._note_pitches - center) / spread) ** 2)
        if last_pitch is not None:
            leap = np.abs(self._note_pitches - last_pitch)
            move = self._note_pitches - last_pitch
            if max_leap > 0 and (q * (leap <= max_leap)).sum() > 1e-12:
                # no big jumps: pitch moves gradually
                q = q * (leap <= max_leap)
            if e is not None:
                li = self._last_interval
                if abs(li) >= 5:
                    # after a big leap, step back the other way (smooth landing)
                    back = (np.sign(move) == -np.sign(li)
                            ) & (leap <= 4) & (leap > 0)
                    if (q * back).sum() > 1e-12:
                        q = q * back
                elif li != 0 and abs(li) <= 3:
                    # a run: keep going the same way by step (stronger when lively)
                    d = np.sign(li)
                    same = (np.sign(move) == d) & (leap <= 4)
                    q = np.where(same, q * (1 + 2.0 * e),
                                 np.where(np.sign(move) == -d, q / (1 + e), q))
            if step_bias > 0:
                q = q * np.exp(-step_bias * leap / 4.0)   # prefer small steps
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

    def _mood_at(self, pos):
        """The mood's settings at a step, blended smoothly between neighbouring 8-bar sections
        (so register, busyness, volume and note emphasis glide), or None when mood is off."""
        if self._mood_pts is None:
            return None
        g = pos / (self._mood_bars * BAR_STEPS)
        i = int(g)
        w = (1 - math.cos(math.pi * (g - i))) / 2
        a = MOODS[self._mood_pts[min(i, len(self._mood_pts) - 1)]]
        b = MOODS[self._mood_pts[min(i + 1, len(self._mood_pts) - 1)]]
        va = _mood_vec(self._mood_pts[min(i, len(self._mood_pts) - 1)])
        vb = _mood_vec(self._mood_pts[min(i + 1, len(self._mood_pts) - 1)])
        S = self._mood
        def mix(k): return a[k] + (b[k] - a[k]) * w
        return {"shift": S * mix("shift"), "dens": 1.0 + S * (mix("dens") - 1.0),
                "vel": S * mix("vel"), "energy": S * mix("energy"),
                "pcw": S * (va + (vb - va) * w)}

    def _energy_at(self, pos):
        """Smoothly interpolated energy (0..1) at a step, or None when variation is off."""
        if self._energy_pts is None:
            return None
        g = pos / (4 * BAR_STEPS)
        i = int(g)
        w = (1 - math.cos(math.pi * (g - i))) / \
            2          # cosine ease: no abrupt changes
        a = self._energy_pts[min(i, len(self._energy_pts) - 1)]
        b = self._energy_pts[min(i + 1, len(self._energy_pts) - 1)]
        e = a + (b - a) * w
        return 0.5 + self._variation * (e - 0.5) if self._variation < 1 else e

    def _chord_pcs_at(self, pos):
        """Pitch classes (triad + 7th) of the planned chord at this step, or None."""
        if not self._chord_names:
            return None
        name = self._chord_names[min(
            pos // BAR_STEPS, len(self._chord_names) - 1)]
        return tuple(TRIADS[name][1]) + (SEVENTH[name],)

    @classmethod
    def choose_chords(cls, symbols):
        """One chord name per bar (and per leftover partial bar) for a segment."""
        pitches = cls._step_pitches(symbols)
        chords, prev = [], None
        for b in range(0, len(pitches), BAR_STEPS):
            bar_p = pitches[b:b + BAR_STEPS]
            counts = Counter(p % 12 for p in bar_p if p is not None)
            total = sum(counts.values())
            first = next(
                (p % 12 for p in bar_p[:STEPS_PER_QUARTER] if p is not None), None)

            best, best_score = None, -1.0
            for name, (root, pcs) in TRIADS.items():
                cover = (sum(counts[pc]
                         for pc in pcs) / total) if total else 0.0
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
        for pc in pcs:                                     # lowest pitch >= 48 -> tones stay in 48..59
            p = 48 + ((pc - 48) % 12)
            tones.append(p)
        return bass, sorted(tones)

    @staticmethod
    def _arpeggio(bass, tones, n_steps, eighth=STEPS_PER_QUARTER // 2):
        """One bar of broken chord: low bass + chord tone, then a rolling pattern of eighth notes."""
        t0, t1, t2 = tones
        pattern = [[bass, t0], [t1], [t2], [t1], [t0], [t1], [t2], [t1]]
        events, used, i = [], 0, 0
        while used < n_steps:
            dur = min(eighth, n_steps - used)
            pitches = pattern[i % len(pattern)]
            ql = Fraction(dur, STEPS_PER_QUARTER)
            if len(pitches) == 1:
                ev = m21.note.Note(pitches[0], quarterLength=ql)
            else:
                ev = m21.chord.Chord(pitches, quarterLength=ql)
            # soft, with a gentle accent on beats 1 and 3
            ev.volume.velocity = 48 if i % 4 == 0 else 36
            events.append(ev)
            used += dur
            i += 1
        return events

    # ------------------------------------------------------------------
    def save_melody(self, melody, bpm=70, file_name="mel.mid", chords=True, chord_style="arp",
                    humanize=True):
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
        rng = random.Random()
        pos = 0
        for symbol, steps in events:
            ql = Fraction(steps, STEPS_PER_QUARTER)
            if symbol == "r":
                mel_part.append(m21.note.Rest(quarterLength=ql))
            else:
                n = m21.note.Note(int(symbol), quarterLength=ql)
                if humanize:
                    # soft overall, accents on the beat, small random variation, long notes a bit warmer
                    v = 62 + (9 if pos % 12 == 0 else 3 if pos % 6 == 0 else 0)
                    v += min(steps, 24) // 6 + rng.randint(-7, 7)
                    m_now = self._mood_at(pos)
                    if m_now is not None:
                        # sad softer, happy / playful brighter
                        v += int(round(m_now["vel"]))
                    e_now = self._energy_at(pos)
                    if e_now is not None:
                        # livelier parts a little louder
                        v += int(round(10 * (e_now - 0.4)))
                    n.volume.velocity = max(30, min(100, v))
                else:
                    n.volume.velocity = 85
                mel_part.append(n)
            pos += steps

        score = m21.stream.Score()
        score.insert(0, mel_part)

        if chords:
            chord_part = m21.stream.Part()
            chord_part.append(m21.instrument.Piano())
            starts = sorted(set(self.segment_starts + [len(melody)]))
            names = []
            for a, b in zip(starts[:-1], starts[1:]):
                if self._chord_names:
                    # the planned progression, restarting at the start of each segment
                    plan, left, bar = [], b - a, 0
                    while left > 0:
                        plan.append((self._chord_names[min(bar, len(self._chord_names) - 1)],
                                     min(BAR_STEPS, left)))
                        left -= BAR_STEPS
                        bar += 1
                else:
                    plan = self.choose_chords(melody[a:b])
                for name, n_steps in plan:
                    names.append(name)
                    ql = Fraction(n_steps, STEPS_PER_QUARTER)
                    bass, tones = self._voicing(name)
                    if chord_style == "block":
                        seventh = 48 + ((SEVENTH[name] - 48) % 12)
                        c = m21.chord.Chord(
                            [bass] + tones + [seventh], quarterLength=ql)
                        c.volume.velocity = 46 + \
                            (rng.randint(-4, 4) if humanize else 4)
                        chord_part.append(c)
                    else:
                        for ev in self._arpeggio(bass, tones, n_steps):
                            chord_part.append(ev)
            score.insert(0, chord_part)
            print("Chord progression (first 16 bars):", " ".join(names[:16]))

        score.write("midi", file_name)
        print(f"Saved {len(events)} melody events"
              f"{' + chords' if chords else ''} to {file_name}")


def apply_model_trust(args):
    """--model-trust t (0..1): 0 = every rule at full strength, 1 = (almost) just the model.
    Scales the arranging rules down together; anything you set explicitly is scaled too."""
    t = max(0.0, min(1.0, args.model_trust))
    if t <= 0:
        return
    s = 1.0 - t
    args.groove *= s
    args.beat_snap *= s
    args.variation *= s
    args.mood *= s
    args.chord_pull = 1.0 + (args.chord_pull - 1.0) * s
    if t >= 0.95:                                   # pure model: no rules on the notes at all
        args.harmony = "free"
        args.max_leap = 0
        args.step_bias = 0.0
        args.pitch_center = 0
        args.max_pitch = 0
        args.rest_scale = 1.0
        args.repeat_penalty = 1.0
        args.bar_lock = False
        args.target_density = 0.0
    else:
        if args.max_leap:
            args.max_leap = int(round(args.max_leap + 6 * t))
        args.step_bias *= s
        args.pitch_spread *= 1.0 + 2.0 * t
        if args.max_pitch:
            args.max_pitch = int(args.max_pitch + round(10 * t))
        args.rest_scale = 1.0 - (1.0 - args.rest_scale) * s
        args.repeat_penalty = args.repeat_penalty ** s
        args.bar_lock = bool(args.bar_lock) and s > 0.5
        if args.target_density > 0:
            args.target_density = args.target_density * s + \
                0.06 * t   # drifts toward the model's own busyness
    print(f"Model trust {t:.2f}: groove {args.groove:.2f}, mood {args.mood:.2f}, variation {args.variation:.2f}, "
          f"chord pull {args.chord_pull:.1f}, max leap {args.max_leap}, repeat penalty {args.repeat_penalty:.2f}, "
          f"harmony {args.harmony}, bar lock {args.bar_lock}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_mix6_best.keras")
    ap.add_argument("--minutes", type=float, default=30.0,
                    help="length of music to generate")
    ap.add_argument("--bpm", type=int, default=70)
    ap.add_argument("--temperature", type=float, default=0.9,
                    help="pitch randomness (lower = safer notes). Does not change the rhythm.")
    ap.add_argument("--onset-boost", type=float, default=1.0,
                    help="multiplies the chance a new note starts. 1.0 = model's own rhythm; "
                         "2.0 = about twice as many notes. Rests are not affected.")
    ap.add_argument("--target-density", type=float, default=0.10,
                    help="keep the share of steps that start a note near this value by adjusting the "
                         "boost automatically (your data: 0.13). 0 = off, use fixed --onset-boost")
    ap.add_argument("--min-pitch", type=int, default=60,
                    help="lowest melody note (60 = middle C). Keeps the melody above the chords.")
    ap.add_argument("--max-pitch", type=int, default=79,
                    help="highest melody note (79 = G5). 0 = no ceiling.")
    ap.add_argument("--pitch-center", type=float, default=68,
                    help="register the melody is gently pulled toward (68 = about G#4). 0 = off.")
    ap.add_argument("--pitch-spread", type=float, default=5.0,
                    help="how wide that pull is, in semitones (smaller = stays closer to the center)")
    ap.add_argument("--max-leap", type=int, default=7,
                    help="largest jump between consecutive notes in semitones (7 = a fifth). 0 = off.")
    ap.add_argument("--step-bias", type=float, default=1.0,
                    help="prefer small steps over jumps (0 = off, 1 = moderate, 2 = strong)")
    ap.add_argument("--rest-scale", type=float, default=0.7,
                    help="multiplies the chance of starting a rest (1.0 = model's own, 0.5 = about half as many rests)")
    ap.add_argument("--harmony", choices=["progression", "free"], default="progression",
                    help="progression = plan a looping chord progression first and steer the melody to it; "
                         "free = old behaviour (guess chords from the melody afterwards)")
    ap.add_argument("--chord-pull", type=float, default=3.0,
                    help="how strongly melody notes favour the current chord's notes (1 = off, 3 = moderate, 6 = strong)")
    ap.add_argument("--groove", type=float, default=0.85,
                    help="0..1: follow a repeating per-bar rhythm pattern for a steady beat "
                         "(0 = off, 0.85 = strong, 1 = strict). Overrides --beat-snap when on.")
    ap.add_argument("--variation", type=float, default=0.8,
                    help="0..1: how much the melody changes character over time (calm / lively stretches, "
                         "runs, bigger leaps) - always changing gradually. 0 = off (constant character).")
    ap.add_argument("--model-trust", type=float, default=0.3,
                    help="0..1: one dial for how much the arranging rules (groove, moods, chords, jump limits, "
                         "repeat control...) shape the output. 0 = fully arranged (default), 1 = almost pure model, "
                         "0.5 = halfway. Scales everything else down together.")
    ap.add_argument("--mood-demo", action="store_true",
                    help="play every mood in turn (sad, nostalgic, dreamy, calm, happy, playful, in between, "
                         "tense) so you can hear each one; 8 moods x --mood-bars")
    ap.add_argument("--mood-bars", type=int, default=16,
                    help="how many bars each mood lasts (16 bars = about 55 s at 70 BPM). "
                         "Longer = easier to hear the changes.")
    ap.add_argument("--mood", type=float, default=0.8,
                    help="0..1: let the mood change (see --mood-bars) between happy, playful, calm, dreamy, "
                         "nostalgic, in between, tense and sad (similar moods are neighbours, and everything "
                         "glides). 0 = one fixed mood.")
    ap.add_argument("--anime-feel", type=float, default=0.7,
                    help="0..1: how often a section uses a classic anime chord loop (royal road F-G-Em-Am, "
                         "Am-F-G-C, Canon-style). 0 = never.")
    ap.add_argument("--bar-lock", action=argparse.BooleanOptionalAction, default=True,
                    help="melody notes that clash with the next chord stop at the bar line, so melody and chords change together")
    ap.add_argument("--humanize", action=argparse.BooleanOptionalAction, default=True,
                    help="vary note volumes (soft, accents on the beat) instead of one fixed volume")
    ap.add_argument("--beat-snap", type=float, default=0.8,
                    help="0..1: how strongly new notes line up with the beat grid (0 = off, 1 = strict)")
    ap.add_argument("--min-note-seconds", type=float, default=0.35,
                    help="shortest allowed note in SECONDS (e.g. 1.0). Overrides --min-note-steps.")
    ap.add_argument("--min-rest-seconds", type=float, default=None,
                    help="shortest allowed rest in SECONDS. Overrides --min-rest-steps.")
    ap.add_argument("--min-note-steps", type=int, default=3,
                    help="shortest allowed note, in steps (12 = one beat; 3 = a 16th note; 6 = an eighth)")
    ap.add_argument("--min-rest-steps", type=int, default=3,
                    help="shortest allowed rest, in steps")
    ap.add_argument("--repeat-penalty", type=float, default=0.05,
                    help="multiplies the chance of repeating the previous pitch (1.0 = off, lower = fewer repeats)")
    ap.add_argument("--chord-style", choices=["arp", "block"], default="block",
                    help="arp = rolling broken chords, block = one held chord per bar")
    ap.add_argument("--rhythm-temperature", type=float, default=1.0,
                    help="leave at 1.0: values above 1 also inflate rests (use --onset-boost instead)")
    ap.add_argument("--top-k", type=int, default=8,
                    help="pick new notes only among the k likeliest pitches (0 = off)")
    ap.add_argument("--seed", default="",
                    help="optional seed symbols, e.g. '60 _ _ 64'")
    ap.add_argument("--max-hold-beats", type=float, default=3.0,
                    help="longest a single note may be held")
    ap.add_argument("--max-rest-beats", type=float,
                    default=0.75, help="longest silence allowed")
    ap.add_argument("--scale-lock", action=argparse.BooleanOptionalAction, default=True,
                    help="block notes outside C major / A minor")
    ap.add_argument("--chords", action=argparse.BooleanOptionalAction, default=True,
                    help="add a chord accompaniment under the melody")
    ap.add_argument("--out", default="mel.mid")
    args = ap.parse_args()
    apply_model_trust(args)

    # 1 step = 5 / BPM seconds
    sec_per_step = 60.0 / args.bpm / STEPS_PER_QUARTER
    if args.min_note_seconds is not None:
        args.min_note_steps = max(1, math.ceil(
            args.min_note_seconds / sec_per_step - 1e-9))
    if args.min_rest_seconds is not None:
        args.min_rest_steps = max(1, math.ceil(
            args.min_rest_seconds / sec_per_step - 1e-9))
    print(f"Shortest note: {args.min_note_steps} steps = {args.min_note_steps * sec_per_step:.2f}s, "
          f"shortest rest: {args.min_rest_steps} steps = {args.min_rest_steps * sec_per_step:.2f}s")
    max_density = 1.0 / args.min_note_steps
    if args.target_density > 0.9 * max_density:
        print(f"WARNING: --target-density {args.target_density} is at or above what a {args.min_note_steps}-step "
              f"minimum note allows (max about {max_density:.3f}). Lower it, e.g. {0.7 * max_density:.3f}.")

    num_steps = int(args.minutes * args.bpm * STEPS_PER_QUARTER)
    print(
        f"Generating {args.minutes} min at {args.bpm} BPM = {num_steps} steps")

    mg = MelodyGenerator(args.model, args.max_hold_beats, args.max_rest_beats, args.scale_lock,
                         args.min_pitch, args.max_pitch or None)
    melody = mg.generate_melody(args.seed, num_steps, SEQUENCE_LENGTH,
                                args.temperature, args.bpm, args.top_k, args.rhythm_temperature,
                                args.onset_boost, args.target_density,
                                args.repeat_penalty, args.min_note_steps, args.min_rest_steps,
                                args.pitch_center or None, args.pitch_spread, args.max_leap,
                                args.step_bias, args.beat_snap, args.rest_scale,
                                args.harmony, args.chord_pull, args.bar_lock, args.groove, args.variation, args.mood, args.anime_feel, args.mood_bars, args.mood_demo)
    mg.save_melody(melody, args.bpm, args.out, args.chords,
                   args.chord_style, args.humanize)
    with open(args.out + ".txt", "w") as fp:
        fp.write(" ".join(melody))
