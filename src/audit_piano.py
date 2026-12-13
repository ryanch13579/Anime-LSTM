# -*- coding: utf-8 -*-
"""
audit_piano.py - checks that every song you train on is 100% piano, and (optionally) moves the others out.

Why: the normal filter lets a file in when >=80% of its notes are piano and then throws the other notes
away. If the melody was played by e.g. strings, what is left is a piano fragment (just accompaniment).
This audit looks at the ORIGINAL source file of every song in usable_data and measures the real share.

A song PASSES when at least --min-share (default 100%) of its non-drum notes are in the allowed piano
programs. Drum tracks are ignored (they are removed during extraction anyway).

Run from the project root:
    python src/audit_piano.py                      (report only, nothing moves)
    python src/audit_piano.py --move               (moves failing songs out of training, see below)

Options:
    --programs 0-5        allowed General-MIDI programs. 0-3 = grand/bright/electric grand/honky-tonk,
                          4-5 = electric pianos (Rhodes etc., common in lofi), 6 = harpsichord, 7 = clavinet.
                          Default 0-5. Use 0-3 for acoustic pianos only.
    --min-share 1.0       needed share of piano notes (0.95 tolerates a few stray notes)
    --trust FOLDER        files from this source folder pass if the whole file has ONE instrument, whatever
                          its patch (for solo-piano scores tagged "music box" etc.). Repeatable.
                          Default: data/anime/kenzie
    --move                move failing usable_data copies into data/_not_piano/ (nothing is deleted; move
                          them back to undo). Then run  python src/events_prep.py  again.

Writes logs/piano_audit.csv with one row per song.
"""

import argparse
import csv
import glob
import os
import shutil
import warnings

from tqdm import tqdm

from add_lofi import load
from pre_process import (
    PREPROCESSED_DATASET_DIR,
    data_dir1,
    data_dir2,
    data_dir3,
    data_dir4,
    usable_data,
)

warnings.filterwarnings("ignore")


def parse_programs(text):
    out = set()
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return out


def source_index():
    idx = {}
    for d in (data_dir1, data_dir2, data_dir3, data_dir4):
        for pat in ("*.mid", "*.midi", "*.MID", "*.MIDI"):
            for p in glob.glob(os.path.join(d, "**", pat), recursive=True):
                idx.setdefault(os.path.basename(p), p)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", default="0-5")
    ap.add_argument("--min-share", type=float, default=1.0)
    ap.add_argument("--trust", action="append", default=None)
    ap.add_argument("--move", action="store_true")
    a = ap.parse_args()
    allowed = parse_programs(a.programs)
    trust = [os.path.normpath(t) for t in (
        a.trust or [os.path.join("data", "anime", "kenzie")])]

    files = []
    for path, subdirs, fs in os.walk(usable_data):
        subdirs[:] = [d for d in subdirs if d != PREPROCESSED_DATASET_DIR]
        files += [os.path.join(path, f)
                  for f in fs if f.lower().endswith((".mid", ".midi"))]
    files.sort()
    src = source_index()
    print(f"{len(files)} songs in training data, {len(src)} source files indexed; allowed programs {sorted(allowed)}")

    rows, counts = [], {"pass": 0, "fail": 0, "no source": 0}
    failed = []
    for f in tqdm(files, desc="Piano audit", unit="song"):
        name = os.path.basename(f)
        s = src.get(name)
        if s is None:
            counts["no source"] += 1
            rows.append((name, "no source found", "", "", ""))
            continue
        pm, err = load(s)
        if pm is None:
            counts["no source"] += 1
            rows.append((name, "source unreadable", err, "", ""))
            continue
        notes = {}
        for i in pm.instruments:
            if not i.is_drum:
                notes[i.program] = notes.get(i.program, 0) + len(i.notes)
        total = sum(notes.values())
        share = sum(n for p, n in notes.items() if p in allowed) / \
            total if total else 0.0
        trusted = any(os.path.normpath(s).startswith(t)
                      for t in trust) and len(notes) == 1 and total > 0
        ok = share >= a.min_share - 1e-9 or trusted
        counts["pass" if ok else "fail"] += 1
        why = "trusted solo-piano folder" if trusted and share < a.min_share else ""
        rows.append((name, "pass" if ok else "FAIL",
                    f"{share:.2f}", sorted(notes), why or os.path.dirname(s)))
        if not ok:
            failed.append(f)

    os.makedirs("logs", exist_ok=True)
    with open(os.path.join("logs", "piano_audit.csv"), "w", newline="", encoding="utf-8") as fp:
        csv.writer(fp).writerows(
            [("file", "result", "piano share", "programs used", "note")] + rows)
    print(
        f"\nPASS {counts['pass']}   FAIL {counts['fail']}   source not found/unreadable {counts['no source']}")
    print("Per-song details: logs/piano_audit.csv  (sort by 'piano share' to see the borderline ones)")
    if counts["no source"]:
        print("'source not found' songs could not be checked - their original file is not in data/ any more.")

    if a.move and failed:
        dest = os.path.join("data", "_not_piano")
        os.makedirs(dest, exist_ok=True)
        for f in failed:
            shutil.move(f, os.path.join(dest, os.path.basename(f)))
        print(
            f"Moved {len(failed)} failing songs to {dest} (move them back to undo).")
        print("Next: python src/events_prep.py  (re-encodes only what is left in training)")
    elif failed:
        print("Nothing moved. Run again with --move to take the failing songs out of training.")


if __name__ == "__main__":
    main()
