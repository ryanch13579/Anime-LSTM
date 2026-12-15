"""
check_chordiness.py - is the "melody" the model learns really a melody?

Your training encoder keeps only the HIGHEST note sounding at every moment (a "skyline").  For a clean tune that
is the tune.  For jazzy / chordal piano (lofi comping, block chords, 7th and 9th voicings) the highest note is just
the top of each chord, so the learned "melody" jumps around with the harmony instead of singing.  This script
measures how much of that is in each group and lists the worst songs.  It changes nothing.

    python src/check_chordiness.py
    python src/check_chordiness.py --worst 25        (more songs in the list)
    python src/check_chordiness.py --flag            (dry run: which songs would be taken out of training)
    python src/check_chordiness.py --flag --move     (move them to data/_not_melodic; nothing is ever deleted)
A song is flagged if chord stabs >= --max-chord (50) OR average top-line jump >= --max-leap (12)
OR big jumps >= --max-big (75).  Add --groups lofi,anime_only to limit which groups are touched.
By default only the lofi group is flagged (that is where the chord-loop packs and noisy transcriptions are).
Use --groups all (or a list) to include others.  Every move is logged in data/_not_melodic/manifest.csv.
Undo:  python src/check_chordiness.py --restore --groups anime_only,classical,downloaded   (moves them back)
After moving or restoring, rerun events_prep.py and train_events.py.

Columns (median over songs):
  chord %    share of note onsets that are 3+ notes struck together (a chord stab)
  poly       average number of notes sounding at each onset
  top leap   average jump (semitones) each time the highest SOUNDING note changes (as in your encoder)
  big leap % share of those jumps that are larger than 5 semitones
A clean tune: chord % low (< ~15), top leap around 2-3, big leap % under ~20.
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pretty_midi
from tqdm import tqdm

from make_groups import build_source_index, list_usable_midis


def measure(path, window=0.04):
    pm = pretty_midi.PrettyMIDI(path)
    notes = sorted(
        (n for i in pm.instruments if not i.is_drum for n in i.notes), key=lambda n: n.start)
    if len(notes) < 20:
        return None
    clusters, cur = [], [notes[0]]
    for n in notes[1:]:
        if n.start - cur[0].start <= window:
            cur.append(n)
        else:
            clusters.append(cur)
            cur = [n]
    clusters.append(cur)
    starts = np.array([n.start for n in notes])
    ends = np.array([n.end for n in notes])
    pitches = np.array([n.pitch for n in notes])
    sounding, top = [], []
    for c in clusters:
        t = c[0].start + 1e-3
        on = (starts <= t) & (ends > t)
        sounding.append(int(on.sum()))
        # highest note SOUNDING (held notes count), like the training encoder
        top.append(int(pitches[on].max()))
    top = np.array(top)
    top = top[np.r_[True, np.diff(top) != 0]] if len(
        top) > 1 else top   # only count real changes of the top line
    iv = np.abs(np.diff(top)) if len(top) > 1 else np.array([0])
    return {
        "chord": float(np.mean([len(c) >= 3 for c in clusters])) * 100,
        "poly": float(np.mean(sounding)),
        "leap": float(iv.mean()),
        "big": float(np.mean(iv > 5)) * 100,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worst", type=int, default=12)
    ap.add_argument("--flag", action="store_true",
                    help="list songs that fail the limits below (dry run)")
    ap.add_argument("--move", action="store_true",
                    help="with --flag: move flagged songs out of the training folder")
    ap.add_argument("--max-chord", type=float, default=50.0)
    ap.add_argument("--max-leap", type=float, default=12.0)
    ap.add_argument("--max-big", type=float, default=75.0)
    ap.add_argument("--groups", default="",
                    help="groups to act on, e.g. lofi or lofi,anime_only, or 'all' (default: lofi)")
    ap.add_argument("--restore", action="store_true",
                    help="move files in data/_not_melodic back into training (use with --groups)")
    a = ap.parse_args()

    if a.restore:
        import shutil

        import make_groups
        dest = os.path.join(os.path.dirname(
            os.path.abspath(make_groups.usable_data)), "_not_melodic")
        if not os.path.isdir(dest):
            raise SystemExit(f"{dest} does not exist - nothing to restore.")
        src_of = dict(build_source_index())
        mpath = os.path.join(dest, "manifest.csv")
        # the manifest knows each file's group (first column)
        if os.path.exists(mpath):
            with open(mpath, encoding="utf-8") as mf:
                for line in mf:
                    parts = line.rstrip("\n").split(",")
                    if len(parts) >= 5:
                        src_of[os.path.basename(
                            ",".join(parts[1:-3]))] = parts[0]
        only = {x.strip() for x in a.groups.split(
            ",") if x.strip() and x.strip() != "all"}
        back, stay = 0, []
        for f in sorted(os.listdir(dest)):
            if not f.lower().endswith((".mid", ".midi")):
                continue
            name, g = f, src_of.get(f)
            if g is None:                                    # a file renamed with a "group_" prefix when it was moved
                for gg in set(src_of.values()):
                    if f.startswith(gg + "_") and src_of.get(f[len(gg) + 1:]) == gg:
                        name, g = f[len(gg) + 1:], gg
            if g is None or (only and g not in only):
                stay.append(f)
                continue
            shutil.move(os.path.join(dest, f), os.path.join(
                make_groups.usable_data, name))
            back += 1
        print(
            f"Restored {back} files into {make_groups.usable_data}; {len(stay)} stay in {dest}.")
        print("Now run: python src/events_prep.py   then   python src/train_events.py")
        return

    source_of = build_source_index()
    rows = defaultdict(list)
    for p in tqdm(list_usable_midis(), desc="Measuring", unit="song"):
        g = source_of.get(os.path.basename(p))
        if g is None:
            continue
        try:
            m = measure(p)
        except Exception:
            continue
        if m:
            rows[g].append((p, m))

    print(f"\n{'group':<12}{'songs':>6}{'chord %':>9}{'poly':>7}{'top leap':>10}{'big leap %':>12}")
    for g, items in rows.items():
        med = {k: np.median([m[k] for _, m in items])
               for k in ("chord", "poly", "leap", "big")}
        print(
            f"{g:<12}{len(items):>6}{med['chord']:>9.0f}{med['poly']:>7.1f}{med['leap']:>10.1f}{med['big']:>12.0f}")

    allsongs = [(g, p, m) for g, items in rows.items() for p, m in items]
    allsongs.sort(key=lambda x: -
                  (x[2]["chord"] + 4 * x[2]["leap"] + x[2]["big"]))
    print(
        f"\n{a.worst} chordiest / jumpiest songs (their top line is least like a melody):")
    for g, p, m in allsongs[:a.worst]:
        print(
            f"  {g:<11} chord {m['chord']:>3.0f}%  leap {m['leap']:>4.1f}  big {m['big']:>3.0f}%  {os.path.basename(p)}")
    if a.flag:
        only = {x.strip() for x in a.groups.split(
            ",") if x.strip() and x.strip() != "all"}
        if not a.groups:
            only = {"lofi"}
        bad = [(g, p, m) for g, p, m in allsongs
               if (not only or g in only)
               and (m["chord"] >= a.max_chord or m["leap"] >= a.max_leap or m["big"] >= a.max_big)]
        print(
            f"\nFlagged {len(bad)} songs (chord >= {a.max_chord:.0f}% or jump >= {a.max_leap:.0f} or big >= {a.max_big:.0f}%):")
        for g, items in rows.items():
            n = sum(1 for b in bad if b[0] == g)
            if n:
                print(f"  {g:<12}{n:>4} of {len(items)} ({n / len(items):.0%})")
        for g, p, m in bad:
            print(
                f"  {g:<11} chord {m['chord']:>3.0f}%  leap {m['leap']:>4.1f}  big {m['big']:>3.0f}%  {os.path.basename(p)}")
        if a.move:
            import shutil

            import make_groups
            dest = os.path.join(os.path.dirname(
                os.path.abspath(make_groups.usable_data)), "_not_melodic")
            os.makedirs(dest, exist_ok=True)
            with open(os.path.join(dest, "manifest.csv"), "a", encoding="utf-8") as mf:
                for g, p, m in bad:
                    target = os.path.join(dest, os.path.basename(p))
                    if os.path.exists(target):
                        target = os.path.join(
                            dest, f"{g}_{os.path.basename(p)}")
                    mf.write(
                        f"{g},{p},{m['chord']:.0f},{m['leap']:.1f},{m['big']:.0f}\n")
                    shutil.move(p, target)
            print(f"\nMoved {len(bad)} files to {dest} (nothing deleted; move them back to undo).\n"
                  f"Now run: python src/events_prep.py   then   python src/train_events.py")
        else:
            print("\nDry run - nothing moved.  Add --move to move them.")
        return
    print("\nNothing was changed or moved.  If lofi is clearly worse than anime_only, those songs are why the lofi\n"
          "style wanders; move the worst ones to a _to_delete folder and rerun events_prep.py + train_events.py.")


if __name__ == "__main__":
    main()
