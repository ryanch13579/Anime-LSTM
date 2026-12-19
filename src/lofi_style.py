# -*- coding: utf-8 -*-
"""
lofi_style.py - makes a MIDI file feel (and optionally sound) lofi. Works on any .mid from either generator.

MIDI part (always):
  * lazy swing on the off-beat eighths, melody played slightly behind the chords
  * small random timing and softer, uneven velocities, rolled (strummed) chords
  * sustain pedal pressed every bar
  * optional slower tempo (--bpm)
Audio part (optional, --wav out.wav):
  * a built-in warm electric-piano style synth (no installs needed), or a real piano with --sf2 FILE.sf2
    (needs pyfluidsynth + FluidSynth installed)
  * tape wobble, low-pass "muffle", soft saturation, room reverb, vinyl crackle and hiss

Run from the project root:
    python src/lofi_style.py outputs\\v2_lofi.mid                      (writes outputs\\v2_lofi_lofi.mid)
    python src/lofi_style.py outputs\\v2_lofi.mid --wav outputs\\v2_lofi.wav
One dial for "normal anime" <-> "full lofi":  --amount 0.5  (0 = clean, 1 = everything below at full strength;
it scales swing, laid-back timing, humanising, soft velocity, tape wobble, crackle and the low-pass muffle)
Options: --bpm 70  --swing 0.58 (0.5 = straight)  --lay-back-ms 18  --humanize-ms 8  --soften 0.8
         --no-pedal  --sf2 FILE.sf2  --muffle-hz 4200  --crackle 0.5  --reverb 0.18  --wobble 1.0
"""

import argparse
import os
import wave

import numpy as np
import pretty_midi

SR = 44100


def stylize(pm, bpm=None, swing=0.58, lay_ms=18.0, hum_ms=8.0, soften=0.8, pedal=True, seed=None, pedal_beats=2):
    rng = np.random.default_rng(seed)
    bpm_in = pm.get_tempo_changes()[1][0] if len(
        pm.get_tempo_changes()[1]) else 120.0
    bpm_out = float(bpm or bpm_in)
    # slower tempo = stretch times
    k = bpm_in / bpm_out
    # seconds per beat in the input
    spb = 60.0 / bpm_in
    out = pretty_midi.PrettyMIDI(initial_tempo=bpm_out)
    insts = [i for i in pm.instruments if not i.is_drum and i.notes]
    mean_pitch = [np.mean([n.pitch for n in i.notes]) for i in insts]
    melody = insts[int(np.argmax(mean_pitch))] if len(insts) > 1 else None

    end_all = 0.0
    for inst in insts:
        is_mel = (melody is None) or (inst is melody)
        # keep the piano sound the generator chose
        new = pretty_midi.Instrument(program=int(inst.program))
        starts = {}
        for n in inst.notes:
            starts.setdefault(round(n.start, 3), []).append(n)
        for t0, group in starts.items():
            group.sort(key=lambda n: n.pitch)
            for j, n in enumerate(group):
                b = n.start / spb
                frac = b - np.floor(b)
                shift = 0.0
                if abs(frac - 0.5) < 0.07:               # off-beat eighth: lazy swing
                    shift = (swing - 0.5) * spb
                dur = n.end - n.start
                s = n.start + shift
                s += (lay_ms / 1000.0) if is_mel else 0.0
                s += rng.normal(0, hum_ms / 1000.0)
                if not is_mel and len(group) > 1:         # roll the chord upward
                    s += j * rng.uniform(0.006, 0.016)
                s = max(0.0, s)
                v = int(np.clip(n.velocity * soften + rng.normal(0, 6), 28, 100))
                new.notes.append(pretty_midi.Note(
                    v, n.pitch, s * k, (s + dur) * k))
                end_all = max(end_all, (s + dur) * k)
        out.instruments.append(new)

    if pedal and out.instruments:
        ped = pretty_midi.Instrument(program=0, name="pedal")
        # pedal changes every 2 beats so melody notes do not smear together
        bar = pedal_beats * spb * k
        t = 0.0
        while t < end_all:
            ped.control_changes.append(
                pretty_midi.ControlChange(64, 127, t + 0.02))
            ped.control_changes.append(pretty_midi.ControlChange(
                64, 0, max(t + bar - 0.06, t + 0.05)))
            t += bar
        out.instruments[0].control_changes.extend(ped.control_changes)
    return out


# ---------------------------------------------------------------- audio
def pedal_intervals(pm):
    ev = sorted((c.time, c.value)
                for i in pm.instruments for c in i.control_changes if c.number == 64)
    iv, down = [], None
    for t, v in ev:
        if v >= 64 and down is None:
            down = t
        elif v < 64 and down is not None:
            iv.append((down, t))
            down = None
    return iv


def render_simple(pm, tone="clear"):
    """Built-in synth.  tone="clear" = bright, crisp acoustic-style piano; tone="warm" = the old soft electric piano."""
    iv = pedal_intervals(pm)
    total = pm.get_end_time() + 3.0
    y = np.zeros(int(total * SR) + 1, np.float32)
    clear = tone == "clear"
    for inst in pm.instruments:
        for n in inst.notes:
            end = n.end
            for a, b in iv:                                   # pedal keeps the note ringing
                if n.pitch < 64 and a <= n.end < b:           # pedal holds bass/chord notes, not the melody
                    end = b
                    break
            f = 440.0 * 2 ** ((n.pitch - 69) / 12.0)
            tau = 2.2 * (1.0 - 0.7 * (n.pitch - 36) /
                         60.0)    # high notes die faster
            tau = max(tau, 0.35)
            dur = (end - n.start) + 0.35
            t = np.arange(int(dur * SR)) / SR
            env = np.exp(-t / tau) * np.minimum(1.0, t / 0.003)
            rel_t = end - n.start
            env *= np.where(t > rel_t, np.exp(-(t - rel_t) / 0.12), 1.0)
            vel = n.velocity / 127.0
            if clear:
                # slight string stiffness: partials a bit sharp
                B = 0.00012 * (f / 261.6) ** 2
                tone_sig = np.zeros_like(t)
                for h in range(1, 9):
                    if f * h > 5500:
                        break                      # no harsh overtones above ~5.5 kHz
                    fh = f * h * np.sqrt(1 + B * h * h)
                    # harder hits = brighter
                    amp = (1.0 / h ** 1.15) * (0.6 + 0.8 * vel)
                    # upper partials die first
                    decay = np.exp(-t * (h - 1) / (1.6 * tau))
                    tone_sig += amp * decay * \
                        (np.sin(2 * np.pi * fh * 0.9994 * t + h) +
                         np.sin(2 * np.pi * fh * 1.0006 * t + 2 * h)) * 0.5
                hammer = (0.18 * vel * np.sin(2 * np.pi * min(f * 3.0, 2500) * t) *
                          # soft thump, low/mid notes only
                          np.exp(-t / 0.01)) if f < 700 else 0.0
                sig = (tone_sig * 0.6 + hammer) * env * vel ** 1.1 * 0.2
            else:
                tone_sig = np.zeros_like(t)
                for h, amp in ((1, 1.0), (2, 0.30), (3, 0.10), (4, 0.05)):
                    for cents in (-3.0, 3.0):
                        tone_sig += amp * \
                            np.sin(2 * np.pi * f * h * 2 **
                                   (cents / 1200.0) * t + h)
                bell = 0.12 * np.sin(2 * np.pi * f * 7.0 *
                                     t) * np.exp(-t / 0.05)
                sig = (tone_sig * 0.5 + bell) * env * vel ** 1.3 * 0.18
            i0 = int(n.start * SR)
            y[i0:i0 + len(sig)] += sig.astype(np.float32)[: len(y) - i0]
    return y


def render_sf2(pm, sf2):
    return pm.fluidsynth(fs=SR, sf2_path=sf2).astype(np.float32)


def lofi_fx(y, muffle=7000.0, crackle=0.5, reverb=0.18, wobble=1.0, seed=0, intro=40.0, late=0.25):
    """Lofi colouring.  Full strength for the first `intro` seconds, then eases down (over ~20 s) to
    `late` x strength for the rest, so a long listen does not tire the ears.  intro<=0 or late>=1 = constant."""
    rng = np.random.default_rng(seed)
    n = len(y)
    t = np.arange(n) / SR
    if intro > 0 and late < 1.0:
        w = late + (1.0 - late) * np.clip(1.0 - (t - intro) /
                                          20.0, 0.0, 1.0)   # 1 -> late
    else:
        w = np.ones(n)
    if wobble > 0:                                           # tape wow & flutter
        warp = wobble * w * (0.0012 * np.sin(2 * np.pi * 0.45 * t) +
                             0.0004 * np.sin(2 * np.pi * 5.1 * t + 1.0))
        y = np.interp(t + warp, t, y).astype(np.float32)
    # filters in the frequency domain
    F = np.fft.rfft(y)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    lo = 1.0 / (1.0 + (35.0 / np.maximum(f, 1e-3)) ** 2)
    dark = np.fft.irfft(F * lo / (1.0 + (f / muffle) ** 4),
                        n).astype(np.float32)
    bright = np.fft.irfft(
        F * lo / (1.0 + (f / 12000.0) ** 4), n).astype(np.float32)
    # muffle eases off after the intro
    y = w * dark + (1 - w) * bright
    # soft tape saturation
    y = np.tanh(1.3 * y) / np.tanh(1.3)
    if reverb > 0:                                           # simple room
        L = int(0.9 * SR)
        ir = rng.normal(0, 1, L) * np.exp(-np.arange(L) / (0.22 * SR))
        ir[0] = 0
        wet = np.fft.irfft(np.fft.rfft(
            y, n + L) * np.fft.rfft(ir / np.sqrt((ir ** 2).sum()), n + L), n + L)[:n]
        y = y + reverb * wet.astype(np.float32)
    if crackle > 0:                                          # vinyl pops + hiss
        pops = np.zeros(n, np.float32)
        idx = rng.integers(0, n, int(n / SR * 7 * crackle))
        pops[idx] = rng.choice([-1, 1], len(idx)) * \
            rng.uniform(0.01, 0.06, len(idx)) * w[idx]
        hiss = rng.normal(0, 0.0025 * crackle, n).astype(np.float32) * w
        y = y + pops + hiss
    y /= max(np.abs(y).max(), 1e-6) / 0.7
    return y.astype(np.float32)


def write_wav(path, y):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("midi")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bpm", type=float, default=None)
    ap.add_argument("--swing", type=float, default=0.58)
    ap.add_argument("--lay-back-ms", type=float, default=18.0)
    ap.add_argument("--humanize-ms", type=float, default=8.0)
    ap.add_argument("--soften", type=float, default=0.8)
    ap.add_argument("--no-pedal", action="store_true")
    ap.add_argument("--wav", default=None)
    ap.add_argument("--sf2", default=None)
    ap.add_argument("--muffle-hz", type=float, default=7000.0)
    ap.add_argument("--crackle", type=float, default=0.5)
    ap.add_argument("--reverb", type=float, default=0.18)
    ap.add_argument("--wobble", type=float, default=1.0)
    ap.add_argument("--amount", type=float, default=1.0,
                    help="0 = clean anime piano, 1 = full lofi (default)")
    ap.add_argument("--tone", choices=["clear", "warm"], default="clear",
                    help="built-in synth: clear = crisp piano (default), warm = old soft e-piano")
    ap.add_argument("--intro", type=float, default=40.0,
                    help="seconds of full lofi effect before it eases off (0 = never ease off)")
    ap.add_argument("--late", type=float, default=0.25,
                    help="effect strength after the intro, 0..1 (1 = no easing)")
    a = ap.parse_args()
    k = min(max(a.amount, 0.0), 1.0)
    a.swing = 0.5 + (a.swing - 0.5) * k
    a.lay_back_ms *= k
    a.humanize_ms *= k
    a.soften = 1.0 - (1.0 - a.soften) * k
    a.crackle *= k
    a.wobble *= k
    a.muffle_hz = 16000.0 - (16000.0 - a.muffle_hz) * k

    pm = pretty_midi.PrettyMIDI(a.midi)
    out = stylize(pm, a.bpm, a.swing, a.lay_back_ms,
                  a.humanize_ms, a.soften, not a.no_pedal)
    path = a.out or os.path.splitext(a.midi)[0] + "_lofi.mid"
    out.write(path)
    print(f"Saved {path}")
    if a.wav:
        y = render_sf2(out, a.sf2) if a.sf2 else render_simple(out, a.tone)
        y = lofi_fx(y, a.muffle_hz, a.crackle, a.reverb,
                    a.wobble, intro=a.intro, late=a.late)
        write_wav(a.wav, y)
        print(f"Saved {a.wav}  ({len(y) / SR:.0f} s)")


if __name__ == "__main__":
    main()
