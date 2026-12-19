# -*- coding: utf-8 -*-
"""
event_generator.py - generates music with the NEW note-event model (train_events.py).

This is the "model first" version: the model decides the notes, their lengths and the rests, with only
light safety rules (key lock, register, jump size, repeat control). Chords are simply guessed from the
melody bar by bar, as in the old generator. The moods, groove, anime loops etc. are NOT in here yet -
first check whether the new model on its own sounds better.

v2: the model was trained with a STYLE tag per song (lofi / anime_only / downloaded / classical), pick it with
--style. Give several to rotate between them, e.g.  --style lofi,anime_only  (switches every --style-bars bars).
--mix blends styles into one sound instead:  --mix lofi=0.6,anime_only=0.4

Examples:
    python event_generator.py --style lofi --minutes 3 --out ev1.mid
    python event_generator.py --minutes 10 --temperature 1.0 --out ev2.mid
    python event_generator.py --no-chords --out melody_only.mid

With --txt it also writes <out>.txt in the old step format, so  python check_runs.py <file_dataset.txt> <out>.txt  still works.
"""

import argparse
import json
import math
import os
import random
import time
from fractions import Fraction

import music21 as m21
import numpy as np
from tqdm import tqdm

from melody_generator import (
    GOOD_MOVES,
    SEVENTH,
    TRIADS,
    MelodyGenerator,
    build_progression,
)

BAR = 48
STEPS_PER_BEAT = 12
BOS, REST = 0, 1
C_MAJOR = {0, 2, 4, 5, 7, 9, 11}
PIANOS = {"grand": 0, "bright": 1, "electric-grand": 2, "rhodes": 4,
          "chorus-ep": 5}   # General MIDI programs, all pianos
CLASH = {1, 11, 13}
# --txt also writes <out>.txt (old step format for check_runs.py)
SAVE_TXT = False
# lowest chord tone above the bass (set by --chord-floor)
CHORD_FLOOR = 55
# semitones added to every chord note (set by --chord-shift)          # semitone gaps that grind: minor 2nd, major 7th, minor 9th
CHORD_SHIFT = 0


def chord_pitches(name, seventh=False):
    """Chord notes, kept LOW (about C2-B3) so the melody has its own space above, and spaced so that no two
    chord notes clash.  A plain triad can never contain a minor 2nd / major 7th.
    seventh=True gives a jazz-style voicing: bass root, then 3rd, 5th and 7th (the root is NOT doubled above the
    bass, which is what lets a major 7th sit safely).  The 7th is dropped for that chord if it would still clash."""
    return [x + CHORD_SHIFT for x in _chord_pitches(name, seventh)]


def _chord_pitches(name, seventh=False):
    root, pcs = TRIADS[name]
    # bass folded into E2..D#3: low, but not rumbling
    bass = 40 + ((root - 40) % 12)
    fl = CHORD_FLOOR
    if not seventh:
        return [bass] + sorted(fl + ((pc - fl) % 12) for pc in pcs)
    mid = sorted(fl + ((pc - fl) % 12)
                 for pc in pcs[1:])           # 3rd and 5th
    sev = mid[-1] + 1
    while (sev - fl) % 12 != (SEVENTH[name] - fl) % 12:
        sev += 1
    notes = [bass] + mid
    if all(abs(sev - n) not in CLASH for n in notes):
        notes.append(sev)
    return notes


_CHORD_MODELS = {}


def latest_model():
    """The newest models/events_vN_best.keras (highest N), so you never have to edit a default after retraining."""
    import glob
    import re
    best = None
    for p in glob.glob(os.path.join("models", "events_v*_best.keras")):
        m = re.search(r"events_v(\d+)_best\.keras$", p.replace("\\", "/"))
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), p)
    return best[1] if best else os.path.join("models", "events_v2_best.keras")


def plan_chords(n_bars, source, style, model_path, vocab_path, temperature=0.9, safe=0.5):
    """One chord name per bar, planned BEFORE the melody.
    source 'loop'  = classic looping progressions (C Am F G ...), no model needed
    source 'model' = the chord LSTM from train_chords.py, optionally steered toward natural chord moves (safe 0..1)"""
    rng = random.Random()
    if source == "loop":
        return build_progression(n_bars, rng, anime=0.4 if style == "anime_only" else 0.0)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from tensorflow import keras
    with open(vocab_path) as fp:
        v = json.load(fp)
    chords, seq, styles = v["chords"], int(v["seq"]), v["styles"]
    sid = styles.index(style) if style in styles else 0
    if model_path not in _CHORD_MODELS:
        _CHORD_MODELS[model_path] = keras.models.load_model(model_path)
    model = _CHORD_MODELS[model_path]
    hist, out = [], []
    for _ in range(n_bars):
        ctx = ([len(chords)] * seq + hist)[-seq:]
        p = np.asarray(model({"chords": np.array([ctx], dtype="int32"),
                              "style": np.full((1, seq), sid, dtype="int32")}, training=False))[0].astype(np.float64)
        prev = chords[hist[-1]] if hist else None
        prior = np.array([(1 - safe) + safe * (0.15 + GOOD_MOVES.get(prev, {}).get(c, 0.0)) if prev else 1.0
                          for c in chords])
        p = (p + 1e-9) ** (1.0 / temperature) * prior
        # at most two bars on the same chord
        if len(hist) >= 2 and hist[-1] == hist[-2]:
            p[hist[-1]] = 0.0
        p /= p.sum()
        c = int(np.random.choice(len(chords), p=p))
        hist.append(c)
        out.append(chords[c])
    return out


def cut_events(events, t0, t1):
    """The part of an event list between step t0 and t1.  A note that started before t0, or is left with
    under a quarter beat, becomes a rest instead of a stub."""
    out, t = [], 0
    for p, d in events:
        s_, e_ = max(t, t0), min(t + d, t1)
        if e_ > s_:
            if p != "r" and (t < t0 or e_ - s_ < 3):
                p = "r"
            out.append((p, e_ - s_))
        t += d
        if t >= t1:
            break
    return out


def fit_events(events, n):
    out = cut_events(events, 0, n)
    have = sum(d for _, d in out)
    if have < n:
        out.append(("r", n - have))
    return out


def phrase_score(ev, chords):
    """How 'tune-like' a phrase is.  Higher = better.  Rewards the same rhythm coming back (bar 1 ~ bar 3,
    bar 2 ~ bar 4), chord notes on the downbeats, mostly stepwise motion, a calm ending on the chord's root or
    another chord note; punishes wide range, repeated-note stutter, too many rests and too few or too many notes."""
    notes, t = [], 0
    for p, d in ev:
        if p != "r":
            notes.append((t, int(p), d))
        t += d
    if len(notes) < 4 or t <= 0:
        return -10.0
    nb = max(1, t // BAR)
    pit = [p for _, p, _ in notes]
    iv = np.abs(np.diff(pit))
    step_share, rep = float(np.mean(iv <= 2)), float(np.mean(iv == 0))
    rest = sum(d for p, d in ev if p == "r") / t
    onsets = [{s_ % BAR for s_, _, _ in notes if s_ // BAR == b}
              for b in range(nb)]

    def jac(x, y):
        return len(x & y) / len(x | y) if (x | y) else 1.0

    rhythm = float(np.mean([jac(onsets[b], onsets[b + 2])
                   for b in range(nb - 2)])) if nb >= 3 else 0.5
    down = [(s_, p) for s_, p, _ in notes if s_ % BAR == 0]
    ct = float(np.mean([(p % 12) in TRIADS[chords[min(
        s_ // BAR, len(chords) - 1)]][1] for s_, p in down])) if down else 0.3
    root, pcs = TRIADS[chords[min(nb - 1, len(chords) - 1)]]
    end_ok = 1.0 if pit[-1] % 12 == root else 0.5 if pit[-1] % 12 in pcs else 0.0
    dens = len(notes) / nb
    return (1.5 * rhythm + 1.0 * ct + 0.8 * min(step_share, 0.65) + 0.6 * end_ok
            - 1.5 * max(0.0, rep - 0.25) - 0.1 *
            max(0, max(pit) - min(pit) - 12)
            - 3.0 * max(0.0, rest - 0.25) - 0.3 * max(0.0, 3 - dens) - 0.15 * max(0.0, dens - 9))


def count_clashes(events, plan, seventh=False):
    """How many melody notes grind against a chord note that is sounding at the same time."""
    bad, t = 0, 0
    for p, d in events:
        if p != "r":
            b0, b1 = t // BAR, (t + d - 1) // BAR
            tones = [x for b in range(b0, min(b1, len(plan) - 1) + 1)
                     for x in chord_pitches(plan[b][0], seventh)]
            if any(abs(p - x) in CLASH for x in tones):
                bad += 1
        t += d
    return bad


class EventGenerator:
    def __init__(self, model_path, vocab_path):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        import tensorflow as tf
        from tensorflow import keras
        tf.get_logger().setLevel("ERROR")

        with open(vocab_path) as fp:
            v = json.load(fp)
        # MIDI numbers; pitch id = index + 2
        self.pitches = v["pitches"]
        # steps; duration id = index + 1
        self.durations = v["durations"]
        self.styles = v.get("styles", [])
        self.window = int(v.get("window", 96))
        self.model = keras.models.load_model(model_path)
        spec = tf.TensorSpec([1, None], tf.int32)
        self._predict = tf.function(
            lambda p, d, s, n, t: self.model(
                {"pitch": p, "dur": d, "pos": s, "npos": n, "style": t}, training=False),
            input_signature=[spec, spec, spec, spec, spec])
        self.note_ids = np.arange(2, len(self.pitches) + 2)
        self.note_pitches = np.array(self.pitches)
        self.dur_steps = np.array(self.durations)

    def blend_styles(self, mix):
        """mix = {"lofi": 0.6, "anime_only": 0.4}.  The style tag is an 8-number vector per style that the
        model learned.  A mix is the weighted average of those vectors, written into one style slot that
        is not part of the mix (in memory only - the model file is never changed).  Returns that slot's name."""
        from tensorflow import keras
        for name in mix:
            if name not in self.styles:
                raise SystemExit(
                    f"Unknown style '{name}' in --mix. This model knows: {', '.join(self.styles)}")
        total = float(sum(mix.values()))
        if total <= 0:
            raise SystemExit("--mix weights must be positive")
        emb = [l for l in self.model.layers
               if isinstance(l, keras.layers.Embedding) and l.input_dim == len(self.styles)]
        if len(emb) != 1:
            raise SystemExit(
                "could not find the style embedding in this model")
        layer = emb[0]
        w = layer.get_weights()[0].copy()
        vec = sum(w[self.styles.index(n)] * (m / total)
                  for n, m in mix.items())
        free = [n for n in self.styles if n not in mix]
        slot = free[0] if free else min(mix, key=mix.get)
        w[self.styles.index(slot)] = vec
        layer.set_weights([w])
        return slot

    def generate(self, minutes, bpm, temperature=0.9, dur_temperature=1.0, top_k=8, min_pitch=57,
                 max_pitch=81, max_leap=9, repeat_penalty=0.3, rest_scale=1.0, min_note=3, max_note=48,
                 max_rest=12, min_rest=3, key_lock=True, styles=("lofi",), style_bars=16,
                 pitch_center=68, pitch_spread=8, max_rest_share=0.30, chord_plan=None, chord_pull=2.0,
                 total_steps=None, quiet=False):
        style_ids = []
        for name in styles:
            if name not in self.styles:
                raise SystemExit(
                    f"Unknown style '{name}'. This model knows: {', '.join(self.styles)}")
            style_ids.append(self.styles.index(name))
        total = int(total_steps) if total_steps else int(
            minutes * bpm * STEPS_PER_BEAT)
        ok = np.ones(len(self.pitches), bool)
        if key_lock:
            ok &= np.isin(self.note_pitches % 12, list(C_MAJOR))
        ok &= (self.note_pitches >= min_pitch) & (
            self.note_pitches <= max_pitch)
        if not ok.any():
            ok[:] = True

        if chord_plan:                                   # per chord: which pitches clash with it / are its own notes
            clash_m = {n: np.array([any(abs(int(p) - x) in CLASH for x in chord_pitches(n)) for p in self.note_pitches])
                       for n in set(chord_plan)}
            tone_m = {n: np.isin(self.note_pitches % 12, list(
                TRIADS[n][1])) for n in set(chord_plan)}

        ctx_p, ctx_d, ctx_s, ctx_n = [BOS] * 4, [BOS] * 4, [0] * 4, [0] * 4
        ctx_t = [style_ids[0]] * 4
        # (duration, was_rest) of the last events, for the rest-share limit
        recent = []
        events, t = [], 0
        last_pitch = None
        last_rest = False
        bar = tqdm(total=total, desc="Generating", unit="step",
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}", disable=quiet)
        t0 = time.time()
        while t < total:
            w = self.window
            sid = style_ids[(t // (style_bars * BAR)) % len(style_ids)]
            # the newest input carries the style we want next
            ctx_t[-1] = sid
            args = [np.array([c[-w:]], dtype=np.int32)
                    for c in (ctx_p, ctx_d, ctx_s, ctx_n, ctx_t)]
            out = self._predict(*args)
            p_pitch = np.asarray(out["pitch_out"])[0, -1].astype(np.float64)
            p_dur = np.asarray(out["dur_out"])[0, -1].astype(np.float64)

            # ---- rest or note? (taken from the model's own probabilities)
            q = p_pitch[self.note_ids] * ok
            tail = recent[-24:]
            rest_share = sum(d for d, r in tail if r) / \
                max(sum(d for d, _ in tail), 1)
            w_rest = 0.0 if (last_rest or rest_share >
                             max_rest_share) else p_pitch[REST] * rest_scale
            is_rest = np.random.random() < w_rest / (w_rest + q.sum() + 1e-12)

            if is_rest:
                lo, hi = min_rest, max_rest
            else:
                lo, hi = min_note, max_note
                if last_pitch is not None:
                    leap = np.abs(self.note_pitches - last_pitch)
                    if max_leap > 0 and (q * (leap <= max_leap)).sum() > 1e-12:
                        q = q * (leap <= max_leap)
                    q = np.where(self.note_pitches == last_pitch,
                                 q * repeat_penalty, q)
                if q.sum() <= 1e-12:
                    q = ok.astype(np.float64)
                if chord_plan:                              # play over the planned chord: no grinding notes, lean to its tones
                    cn = chord_plan[min(t // BAR, len(chord_plan) - 1)]
                    qc = q * ~clash_m[cn]
                    if qc.sum() > 1e-12:
                        q = qc
                    boost = chord_pull if t % STEPS_PER_BEAT == 0 else 1 + \
                        (chord_pull - 1) * 0.4
                    q = np.where(tone_m[cn], q * boost, q)
                if pitch_spread and pitch_spread > 0:       # gentle pull toward the middle register
                    q = q * \
                        np.exp(-0.5 * ((self.note_pitches -
                               pitch_center) / pitch_spread) ** 2)
                    if q.sum() <= 1e-12:
                        q = ok.astype(np.float64)
                lg = np.log(q + 1e-10) / temperature
                lg[q <= 0] = -np.inf
                q = np.exp(lg - lg.max())
                q /= q.sum()
                if top_k and top_k < len(q):
                    cut = np.sort(q)[-top_k]
                    q = np.where(q < cut, 0.0, q)
                    q /= q.sum()
                pitch = int(self.note_pitches[np.random.choice(len(q), p=q)])

            # ---- duration
            dmask = (self.dur_steps >= lo) & (self.dur_steps <= hi)
            if not dmask.any():
                dmask[:] = True
            if chord_plan and not is_rest:               # don't hold a note into a chord it grinds against
                nb = t // BAR + 1
                if nb < len(chord_plan) and clash_m[chord_plan[nb]][self.pitches.index(pitch)]:
                    m2 = dmask & (self.dur_steps <= nb * BAR - t)
                    if m2.any():
                        dmask = m2
            # id 0 is "start", skip it
            pd = p_dur[1:] * dmask
            if pd.sum() <= 1e-12:
                pd = dmask.astype(np.float64)
            lg = np.log(pd + 1e-10) / dur_temperature
            lg[pd <= 0] = -np.inf
            pd = np.exp(lg - lg.max())
            pd /= pd.sum()
            di = int(np.random.choice(len(pd), p=pd))
            dur = int(self.dur_steps[di])

            # ---- record the event (and feed it back in)
            if is_rest:
                events.append(("r", dur))
                pid = REST
            else:
                events.append((pitch, dur))
                pid = self.pitches.index(pitch) + 2
                last_pitch = pitch
            last_rest = is_rest
            recent.append((dur, is_rest))
            ctx_p.append(pid)
            ctx_d.append(di + 1)
            ctx_t.append(sid)
            ctx_s.append(t % BAR)
            ctx_n.append((t + dur) % BAR)
            t += dur
            bar.update(dur)
            if len(events) % 10 == 0:
                bar.set_postfix_str(f"events {len(events)}")
        bar.close()
        if not quiet:
            print(f"Done in {time.time() - t0:.1f}s")
        return events

    # ------------------------------------------------------------------
    def best_phrase(self, n_steps, chords, cands, gen):
        """Generate `cands` phrases with the model and keep the most tune-like one (the model still writes every note)."""
        best, best_s = None, -1e9
        for _ in range(max(1, cands)):
            ev = fit_events(self.generate(0, gen["bpm"], **{k: v for k, v in gen.items() if k != "bpm"},
                                          chord_plan=chords, total_steps=n_steps, quiet=True), n_steps)
            sc = phrase_score(ev, chords)
            if sc > best_s:
                best, best_s = ev, sc
        return best

    def vary(self, theme, n_steps, chords, cands, gen):
        """Same opening as the theme, a fresh answer for the second half (question and answer)."""
        half = (n_steps // BAR // 2) * BAR
        best, best_s = None, -1e9
        for _ in range(max(1, cands)):
            alt = fit_events(self.generate(0, gen["bpm"], **{k: v for k, v in gen.items() if k != "bpm"},
                                           chord_plan=chords, total_steps=n_steps, quiet=True), n_steps)
            ev = cut_events(theme, 0, half) + cut_events(alt, half, n_steps)
            sc = phrase_score(ev, chords)
            if sc > best_s:
                best, best_s = ev, sc
        return best

    def compose(self, structure, total_steps, make_chords, cands, phrase_bars, gen):
        """A theme (A) that keeps coming back, so the piece has a melody you can recognise:
           aaba = A, A-with-new-ending, B (new, a bit higher), A      abab = A, B, A-varied, B-varied
        A is made once and stays for the whole piece; B and the variations are new each round."""
        n = phrase_bars * BAR
        chords_a = make_chords(phrase_bars)
        theme = self.best_phrase(n, chords_a, cands, gen)
        cycle = {"aaba": ["A", "a", "B", "A"],
                 "abab": ["A", "B", "a", "b"]}[structure]
        gen_b = {**gen, "pitch_center": gen["pitch_center"] + 3}
        events, chords_out, names, used = [], [], [], 0
        while used < total_steps:
            chords_b = make_chords(phrase_bars)
            for _ in range(3):
                if chords_b != chords_a:
                    break
                chords_b = make_chords(phrase_bars)
            part_b = None
            for tok in cycle:
                if tok == "A":
                    ph, ch = theme, chords_a
                elif tok == "a":
                    ph, ch = self.vary(theme, n, chords_a,
                                       cands, gen), chords_a
                elif tok == "B":
                    part_b = self.best_phrase(n, chords_b, cands, gen_b)
                    ph, ch = part_b, chords_b
                else:
                    ph, ch = self.vary(part_b, n, chords_b,
                                       cands, gen_b), chords_b
                events += ph
                chords_out += ch
                names.append(tok)
                used += n
                if used >= total_steps:
                    break
        print(f"Structure {structure}: " + " ".join(names) +
              f"  ({phrase_bars}-bar phrases; A is the theme)")
        return events, chords_out

    @staticmethod
    def to_steps(events):
        out = []
        for p, d in events:
            if p == "r":
                out += ["r"] * d
            else:
                out += [str(p)] + ["_"] * (d - 1)
        return out

    @staticmethod
    def report(events):
        notes = [(p, d) for p, d in events if p != "r"]
        rests = [d for p, d in events if p == "r"]
        total = sum(d for _, d in events)
        t, on_beat = 0, 0
        for p, d in events:
            if p != "r" and t % STEPS_PER_BEAT == 0:
                on_beat += 1
            t += d
        P = np.array([p for p, _ in notes])
        nd = np.array([d for _, d in notes])
        print(f"{len(events)} events: {len(notes)} notes, {len(rests)} rests "
              f"({sum(rests) / max(total, 1):.1%} of the time in rests)")
        print(f"note length (steps; 12 = 1 beat): median {np.median(nd):.0f}, p95 {np.percentile(nd, 95):.0f}, "
              f"max {nd.max()}; {on_beat / max(len(notes), 1):.0%} of notes start on a beat")
        iv = np.abs(np.diff(P)) if len(P) > 1 else np.array([0])
        print(f"average pitch {P.mean():.1f}, average jump {iv.mean():.1f} semitones, "
              f"{np.mean(iv == 0):.0%} of notes repeat the previous pitch")

    def fix_clashes(self, events, plan, min_pitch, max_pitch, max_leap, min_note, key_lock=True, seventh=False):
        """Make sure no melody note grinds against the chord underneath it.  Notes that already fit are never
        touched.  A clashing note first gets cut short if it only clashes after the chord changes; otherwise it
        moves the smallest distance to a pitch that fits (a chord tone if possible).  Returns (events, n_changed)."""
        allowed = [int(p) for p in self.note_pitches
                   if min_pitch <= p <= max_pitch and (not key_lock or p % 12 in C_MAJOR)]
        out, t, changed, prev = [], 0, 0, None
        for p, d in events:
            if p == "r":
                out.append((p, d))
                t += d
                continue
            b0, b1 = t // BAR, min((t + d - 1) // BAR, len(plan) - 1)
            own = chord_pitches(plan[min(b0, len(plan) - 1)][0], seventh)

            def fits(q, bars):
                return all(abs(q - x) not in CLASH for b in bars for x in chord_pitches(plan[b][0], seventh))

            bars = list(range(min(b0, len(plan) - 1), b1 + 1))
            if fits(p, bars):
                out.append((p, d))
                prev = p
                t += d
                continue
            changed += 1
            first_ok = fits(p, bars[:1])
            cut = (b0 + 1) * BAR - t
            if first_ok and cut >= min_note:                    # only clashes with the NEXT chord: end it early
                out.append((p, cut))
                if d - cut > 0:
                    out.append(("r", d - cut))
                prev = p
                t += d
                continue
            cands = [q for q in allowed if fits(q, bars) and abs(q - p) <= 4
                     and (prev is None or max_leap <= 0 or abs(q - prev) <= max_leap + 2)]
            if cands:
                tone_pcs = {x % 12 for x in own}
                q = min(cands, key=lambda c: (abs(c - p) +
                        (0 if c % 12 in tone_pcs else 1.5), c))
                out.append((q, d))
                prev = q
            else:
                # nothing nearby fits: leave a rest instead of a clash
                out.append(("r", d))
            t += d
        return out, changed

    def save(self, events, bpm, out, chords=True, plan=None, seventh=False, piano="grand", dynamics=0.0):
        steps = self.to_steps(events)
        rng = random.Random()

        def make_piano():
            inst = m21.instrument.Piano()
            inst.midiProgram = PIANOS[piano]
            return inst

        pit = sorted(int(p) for p, _ in events if p != "r")
        mid_pitch = pit[len(pit) // 2] if pit else 64

        def melody_velocity(t, p, d):
            """Phrase-shaped loudness instead of random noise: strong beats are louder, higher notes a little louder,
            each 2 bars swells and fades, longer notes get more weight.  Same position + same note = same loudness,
            so a returning theme is played the same way each time.  dynamics 0 = flat, 1 = full shaping."""
            accent = 9 if t % BAR == 0 else 5 if t % STEPS_PER_BEAT == 0 else 2 if t % 6 == 0 else 0
            contour = max(-6, min(6, (p - mid_pitch) * 0.6))
            arch = 6 * math.sin(math.pi * (t % (2 * BAR)) / (2 * BAR))
            length = min(d, 24) // 8
            return 68 + dynamics * (accent + contour + arch + length - 3) + rng.randint(-2, 2)

        mel = m21.stream.Part()
        mel.append(make_piano())
        mel.append(m21.tempo.MetronomeMark(number=bpm))
        t = 0
        for p, d in events:
            ql = Fraction(d, STEPS_PER_BEAT)
            if p == "r":
                mel.append(m21.note.Rest(quarterLength=ql))
            else:
                n = m21.note.Note(int(p), quarterLength=ql)
                n.volume.velocity = int(
                    max(35, min(105, melody_velocity(t, int(p), d))))
                mel.append(n)
            t += d
        score = m21.stream.Score()
        score.insert(0, mel)
        if chords:
            cp = m21.stream.Part()
            cp.append(make_piano())
            names = []
            chord_t = 0
            for name, n_steps in (plan or MelodyGenerator.choose_chords(steps)):
                names.append(name)
                c = m21.chord.Chord(chord_pitches(
                    name, seventh), quarterLength=Fraction(n_steps, STEPS_PER_BEAT))
                c.volume.velocity = 46 + \
                    int(dynamics * (4 if chord_t % BAR == 0 else 0)) + \
                    rng.randint(-2, 2)
                chord_t += n_steps
                cp.append(c)
            score.insert(0, cp)
            print("Chord progression (first 16 bars):", " ".join(names[:16]))
        score.write("midi", out)
        if SAVE_TXT:
            with open(out + ".txt", "w") as fp:
                fp.write(" ".join(steps))
        print(f"Saved {out}" + (f" (and {out}.txt)" if SAVE_TXT else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="default: the newest models/events_vN_best.keras")
    ap.add_argument("--vocab", default=None,
                    help="default: the vocab file that belongs to --model")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--bpm", type=int, default=70)
    ap.add_argument("--style", default="lofi",
                    help="lofi, anime_only, downloaded or classical; comma list rotates, e.g. lofi,anime_only")
    ap.add_argument("--mix", default="",
                    help='blend styles into ONE sound, e.g. --mix lofi=0.6,anime_only=0.4 (instead of --style)')
    ap.add_argument("--style-bars", type=int, default=16,
                    help="bars before switching to the next style in the list")
    ap.add_argument("--pitch-center", type=int, default=68)
    ap.add_argument("--pitch-spread", type=float, default=8,
                    help="pull toward --pitch-center (semitones, 0 = off)")
    ap.add_argument("--max-rest-share", type=float, default=0.30,
                    help="no new rest while rests exceed this share of the last ~2 bars")
    ap.add_argument("--temperature", type=float, default=0.9,
                    help="pitch randomness (lower = safer notes)")
    ap.add_argument("--dur-temperature", type=float,
                    default=1.0, help="note-length randomness")
    ap.add_argument("--top-k", type=int, default=8,
                    help="choose new notes among the k likeliest pitches (0 = off)")
    ap.add_argument("--min-pitch", type=int, default=57)
    ap.add_argument("--max-pitch", type=int, default=81)
    ap.add_argument("--max-leap", type=int, default=9,
                    help="largest jump between notes in semitones (0 = off)")
    ap.add_argument("--repeat-penalty", type=float, default=0.3,
                    help="chance multiplier for repeating the pitch (1 = off)")
    ap.add_argument("--rest-scale", type=float, default=1.0,
                    help="multiplies the chance of a rest (<1 = fewer rests)")
    ap.add_argument("--min-note-seconds", type=float, default=0.2)
    ap.add_argument("--max-hold-beats", type=float, default=4.0)
    ap.add_argument("--max-rest-beats", type=float, default=1.0)
    ap.add_argument(
        "--scale-lock", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--chords", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--chords-from", choices=["auto", "model", "loop", "melody"], default="auto",
                    help="plan chords first: model = chord LSTM (train_chords.py), loop = classic loops, "
                         "melody = guess chords after the melody (old way); auto = model if trained, else loop")
    ap.add_argument("--chord-model", default="models/chords_v1.keras")
    ap.add_argument("--chord-vocab", default="models/chords_v1_vocab.json")
    ap.add_argument("--chord-temperature", type=float, default=0.9,
                    help="chord surprise (lower = more predictable)")
    ap.add_argument("--chord-safe", type=float, default=0.5,
                    help="0-1: steer the chord model toward classic chord moves")
    ap.add_argument("--chord-pull", type=float, default=2.0,
                    help="how strongly melody notes favour chord tones (1 = off)")
    ap.add_argument("--piano", choices=list(PIANOS), default="grand",
                    help="which piano sound the MIDI asks for (General MIDI program): grand, bright, electric-grand, "
                         "rhodes (the classic lofi keys), chorus-ep. The sound you HEAR still depends on your player/soundfont.")
    ap.add_argument("--structure", choices=["aaba", "abab", "free"], default="aaba",
                    help="aaba/abab = a theme that returns (consistent melody); free = old endless wandering")
    ap.add_argument("--candidates", type=int, default=8,
                    help="phrases the model writes for each section; the most tune-like one is kept")
    ap.add_argument("--phrase-bars", type=int, default=4,
                    help="bars per phrase (even number, 4 or 8)")
    ap.add_argument("--chord-shift", type=int, default=0,
                    help="raise (+12) or lower the chords and bass by this many semitones; use 12 if the bass sounds too low")
    ap.add_argument("--chord-floor", type=int, default=55,
                    help="lowest note for the chord tones above the bass (55 = G3); lower = fuller but muddier")
    ap.add_argument("--dynamics", type=float, default=0.0,
                    help="how strongly the volume follows the phrase (accents, swells, higher=louder); 0 = flat")
    ap.add_argument("--fix-clashes", action=argparse.BooleanOptionalAction, default=True,
                    help="stop melody notes grinding against the chords (minor 2nd / major 7th / minor 9th)")
    ap.add_argument("--sevenths", action=argparse.BooleanOptionalAction, default=False,
                    help="jazz-style 7th chords (root, 3rd, 5th, 7th; the lofi/jazz-piano sound) when the 7th does not clash")
    ap.add_argument("--txt", action="store_true",
                    help="also write <out>.txt (old step format, only needed for check_runs.py)")
    ap.add_argument("--out", default="ev.mid")
    a = ap.parse_args()

    CHORD_SHIFT = a.chord_shift
    CHORD_FLOOR = a.chord_floor
    SAVE_TXT = a.txt
    if not a.model:
        a.model = latest_model()
    if not a.vocab:
        a.vocab = (a.model[:-len("_best.keras")] if a.model.endswith("_best.keras")
                   else os.path.splitext(a.model)[0]) + "_vocab.json"
    print(f"Using model {a.model} and vocab {a.vocab}")
    sec_per_step = 60.0 / a.bpm / STEPS_PER_BEAT
    min_note = max(1, math.ceil(a.min_note_seconds / sec_per_step - 1e-9))
    print(f"Shortest note: {min_note} steps = {min_note * sec_per_step:.2f}s")
    g = EventGenerator(a.model, a.vocab)
    style_list = [x.strip() for x in a.style.split(",")]
    if a.mix:
        try:
            mix = {k.strip(): float(v) for k, v in (p.split("=")
                                                    for p in a.mix.split(","))}
        except ValueError:
            raise SystemExit(
                "--mix looks like:  --mix lofi=0.6,anime_only=0.4")
        slot = g.blend_styles(mix)
        style_list = [slot]
        tot = sum(mix.values())
        print("Style blend: " +
              " + ".join(f"{m / tot:.0%} {n}" for n, m in mix.items()))
    chord_names = None
    if a.structure != "free":
        if a.phrase_bars < 2 or a.phrase_bars % 2:
            raise SystemExit(
                "--phrase-bars must be an even number such as 4 or 8")
        src = a.chords_from
        if src in ("auto", "melody"):
            src = "model" if (src == "auto" and os.path.exists(
                a.chord_model) and os.path.exists(a.chord_vocab)) else "loop"
        lead = max(mix, key=mix.get) if a.mix else style_list[0]
        print(
            f"Chords for each phrase planned first ({src}); melody: best of {a.candidates} per phrase")
        gen = dict(bpm=a.bpm, temperature=a.temperature, dur_temperature=a.dur_temperature, top_k=a.top_k,
                   min_pitch=a.min_pitch, max_pitch=a.max_pitch, max_leap=a.max_leap,
                   repeat_penalty=a.repeat_penalty, rest_scale=a.rest_scale, min_note=min_note,
                   max_note=int(a.max_hold_beats * STEPS_PER_BEAT), max_rest=int(a.max_rest_beats * STEPS_PER_BEAT),
                   key_lock=a.scale_lock, styles=style_list, style_bars=a.style_bars,
                   pitch_center=a.pitch_center, pitch_spread=a.pitch_spread, max_rest_share=a.max_rest_share,
                   chord_pull=a.chord_pull)
        t0 = time.time()
        ev, chord_names = g.compose(a.structure, int(a.minutes * a.bpm * STEPS_PER_BEAT),
                                    lambda nb: plan_chords(nb, src, lead, a.chord_model, a.chord_vocab,
                                                           a.chord_temperature, a.chord_safe),
                                    a.candidates, a.phrase_bars, gen)
        print(f"Composed in {time.time() - t0:.0f}s")
    elif a.chords and a.chords_from != "melody":
        src = a.chords_from
        if src == "auto":
            src = "model" if os.path.exists(
                a.chord_model) and os.path.exists(a.chord_vocab) else "loop"
        lead = max(mix, key=mix.get) if a.mix else style_list[0]
        n_bars = int(math.ceil(a.minutes * a.bpm * STEPS_PER_BEAT / BAR)) + 3
        chord_names = plan_chords(
            n_bars, src, lead, a.chord_model, a.chord_vocab, a.chord_temperature, a.chord_safe)
        print(f"Chords planned first ({src}" + (f", style {lead}" if src == "model" else "") + "): "
              + " ".join(chord_names[:16]) + " ...")
    if a.structure == "free":
        ev = g.generate(a.minutes, a.bpm, a.temperature, a.dur_temperature, a.top_k, a.min_pitch, a.max_pitch,
                        a.max_leap, a.repeat_penalty, a.rest_scale, min_note,
                        int(a.max_hold_beats *
                            STEPS_PER_BEAT), int(a.max_rest_beats * STEPS_PER_BEAT),
                        key_lock=a.scale_lock, styles=style_list, style_bars=a.style_bars,
                        pitch_center=a.pitch_center, pitch_spread=a.pitch_spread, max_rest_share=a.max_rest_share,
                        chord_plan=chord_names, chord_pull=a.chord_pull)
    plan = None
    if a.chords:
        if chord_names:
            total_steps = sum(d for _, d in ev)
            plan = [(n, min(BAR, total_steps - i * BAR))
                    for i, n in enumerate(chord_names) if total_steps - i * BAR > 0]
        else:
            plan = MelodyGenerator.choose_chords(EventGenerator.to_steps(ev))
        n_notes = sum(1 for p, _ in ev if p != "r")
        before = count_clashes(ev, plan, a.sevenths)
        if a.fix_clashes:
            ev, changed = g.fix_clashes(ev, plan, a.min_pitch, a.max_pitch, a.max_leap, min_note,
                                        a.scale_lock, a.sevenths)
            print(f"Clash check: {before} of {n_notes} notes ({before / max(n_notes, 1):.0%}) ground against a chord; "
                  f"fixed -> {count_clashes(ev, plan, a.sevenths)} left. "
                  f"{changed} notes shortened or nudged by at most 4 semitones; the rest is untouched.")
        else:
            print(
                f"Clash check: {before} of {n_notes} notes ground against a chord (fix is off).")
    g.report(ev)
    g.save(ev, a.bpm, a.out, a.chords, plan, a.sevenths, a.piano, a.dynamics)
