# -*- coding: utf-8 -*-
"""
event_generator.py - generates music with the NEW note-event model (train_events.py).

This is the "model first" version: the model decides the notes, their lengths and the rests, with only
light safety rules (key lock, register, jump size, repeat control). Chords are simply guessed from the
melody bar by bar, as in the old generator. The moods, groove, anime loops etc. are NOT in here yet -
first check whether the new model on its own sounds better.

v2: the model was trained with a STYLE tag per song (lofi / anime_only / downloaded / classical), pick it with
--style. Give several to rotate between them, e.g.  --style lofi,anime_only  (switches every --style-bars bars).

Examples:
    python event_generator.py --style lofi --minutes 3 --out ev1.mid
    python event_generator.py --minutes 10 --temperature 1.0 --out ev2.mid
    python event_generator.py --no-chords --out melody_only.mid

Also writes <out>.txt in the old step format, so  python check_runs.py <file_dataset.txt> <out>.txt  still works.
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

from melody_generator import SEVENTH, MelodyGenerator

BAR = 48
STEPS_PER_BEAT = 12
BOS, REST = 0, 1
C_MAJOR = {0, 2, 4, 5, 7, 9, 11}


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

    def generate(self, minutes, bpm, temperature=0.9, dur_temperature=1.0, top_k=8, min_pitch=57,
                 max_pitch=81, max_leap=9, repeat_penalty=0.3, rest_scale=1.0, min_note=3, max_note=48,
                 max_rest=12, min_rest=3, key_lock=True, styles=("lofi",), style_bars=16,
                 pitch_center=68, pitch_spread=8, max_rest_share=0.30):
        style_ids = []
        for name in styles:
            if name not in self.styles:
                raise SystemExit(
                    f"Unknown style '{name}'. This model knows: {', '.join(self.styles)}")
            style_ids.append(self.styles.index(name))
        total = int(minutes * bpm * STEPS_PER_BEAT)
        ok = np.ones(len(self.pitches), bool)
        if key_lock:
            ok &= np.isin(self.note_pitches % 12, list(C_MAJOR))
        ok &= (self.note_pitches >= min_pitch) & (
            self.note_pitches <= max_pitch)
        if not ok.any():
            ok[:] = True

        ctx_p, ctx_d, ctx_s, ctx_n = [BOS] * 4, [BOS] * 4, [0] * 4, [0] * 4
        ctx_t = [style_ids[0]] * 4
        # (duration, was_rest) of the last events, for the rest-share limit
        recent = []
        events, t = [], 0
        last_pitch = None
        last_rest = False
        bar = tqdm(total=total, desc="Generating", unit="step",
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}")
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
        print(f"Done in {time.time() - t0:.1f}s")
        return events

    # ------------------------------------------------------------------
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

    def save(self, events, bpm, out, chords=True):
        steps = self.to_steps(events)
        rng = random.Random()
        mel = m21.stream.Part()
        mel.append(m21.instrument.Piano())
        mel.append(m21.tempo.MetronomeMark(number=bpm))
        t = 0
        for p, d in events:
            ql = Fraction(d, STEPS_PER_BEAT)
            if p == "r":
                mel.append(m21.note.Rest(quarterLength=ql))
            else:
                n = m21.note.Note(int(p), quarterLength=ql)
                v = 62 + (9 if t % 12 == 0 else 3 if t %
                          6 == 0 else 0) + min(d, 24) // 6 + rng.randint(-7, 7)
                n.volume.velocity = max(30, min(100, v))
                mel.append(n)
            t += d
        score = m21.stream.Score()
        score.insert(0, mel)
        if chords:
            cp = m21.stream.Part()
            cp.append(m21.instrument.Piano())
            names = []
            for name, n_steps in MelodyGenerator.choose_chords(steps):
                names.append(name)
                bass, tones = MelodyGenerator._voicing(name)
                seventh = 48 + ((SEVENTH[name] - 48) % 12)
                c = m21.chord.Chord(
                    [bass] + tones + [seventh], quarterLength=Fraction(n_steps, STEPS_PER_BEAT))
                c.volume.velocity = 46 + rng.randint(-4, 4)
                cp.append(c)
            score.insert(0, cp)
            print("Chord progression (first 16 bars):", " ".join(names[:16]))
        score.write("midi", out)
        with open(out + ".txt", "w") as fp:
            fp.write(" ".join(steps))
        print(f"Saved {out} (and {out}.txt)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/events_v2_best.keras")
    ap.add_argument("--vocab", default="models/events_v2_vocab.json")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--bpm", type=int, default=70)
    ap.add_argument("--style", default="lofi",
                    help="lofi, anime_only, downloaded or classical; comma list rotates, e.g. lofi,anime_only")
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
    ap.add_argument("--out", default="ev.mid")
    a = ap.parse_args()

    sec_per_step = 60.0 / a.bpm / STEPS_PER_BEAT
    min_note = max(1, math.ceil(a.min_note_seconds / sec_per_step - 1e-9))
    print(f"Shortest note: {min_note} steps = {min_note * sec_per_step:.2f}s")
    g = EventGenerator(a.model, a.vocab)
    ev = g.generate(a.minutes, a.bpm, a.temperature, a.dur_temperature, a.top_k, a.min_pitch, a.max_pitch,
                    a.max_leap, a.repeat_penalty, a.rest_scale, min_note,
                    int(a.max_hold_beats *
                        STEPS_PER_BEAT), int(a.max_rest_beats * STEPS_PER_BEAT),
                    key_lock=a.scale_lock, styles=[x.strip() for x in a.style.split(",")], style_bars=a.style_bars,
                    pitch_center=a.pitch_center, pitch_spread=a.pitch_spread, max_rest_share=a.max_rest_share)
    g.report(ev)
    g.save(ev, a.bpm, a.out, a.chords)
