#!/usr/bin/env python3
"""
check_grid.py - are the converted MIDI files sitting on the beat grid correctly?

    python src/check_grid.py                         (default folder data/lofi/youtube)
    python src/check_grid.py --dir data/lofi/youtube --prefix v2_

For every file: where do the note starts fall inside a beat (12 steps) and inside a bar (48 steps)?
A healthy lofi file has most notes at step 0 (on the beat), many at 6 or 8 (the "and" / swung
eighth), and the bar histogram peaks at 0.  A peak at 11 or 1 means the whole grid is a hair off.
"""
import argparse
import collections
import glob
import os

import numpy as np
import pretty_midi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("data", "lofi", "youtube"))
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(
        a.dir, "**", a.prefix + "*.mid"), recursive=True))
    print(f"{len(files)} files in {a.dir}")
    if not files:
        return
    beat_hist = collections.Counter()
    bar_hist = collections.Counter()
    rows = []
    for f in files:
        try:
            pm = pretty_midi.PrettyMIDI(f)
        except Exception:
            continue
        bpm = pm.get_tempo_changes()[1][0]
        step = 60.0 / bpm / 12
        st = [round(n.start / step) for i in pm.instruments for n in i.notes]
        if not st:
            continue
        on = sum(s % 12 == 0 for s in st) / len(st)
        rows.append((os.path.basename(f), len(st), bpm, on, collections.Counter(
            s % 12 for s in st).most_common(1)[0][0]))
        beat_hist.update(s % 12 for s in st)
        bar_hist.update(s % 48 for s in st)
    tot = sum(beat_hist.values())
    print("\nnote starts by position inside a beat (12 steps = one beat):")
    for k in range(12):
        share = beat_hist[k] / tot
        print(f"  step {k:2d}  {share:5.1%}  {'#' * int(share * 120)}")
    print("\nnote starts by beat inside a bar (48 steps = 4 beats), share per beat:")
    for b in range(4):
        print(
            f"  beat {b + 1}: {sum(bar_hist[s] for s in range(b * 12, b * 12 + 12)) / tot:5.1%}")
    odd = [r for r in rows if r[3] < 0.12]
    print(
        f"\nfiles with under 12% of notes exactly on a beat: {len(odd)} of {len(rows)}")
    for r in sorted(odd, key=lambda r: r[3])[:15]:
        print(
            f"  {r[0][:55]:55s} on-beat {r[3]:.0%}  most common step {r[4]}  bpm {r[2]:.0f}")
    print(f"\nall files together: on-beat {beat_hist[0] / tot:.1%}")


if __name__ == "__main__":
    main()
