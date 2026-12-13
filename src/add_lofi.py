# -*- coding: utf-8 -*-
"""
add_lofi.py - re-scans your LOFI source folder with RELAXED rules and adds the extra songs to usable_data.

The normal filter (pre_process.py) keeps only files that are >=80% piano AND 50-90 BPM, and it only looks
at *.mid (not *.midi). Lofi is only a few % of your music, so this script is more generous, for lofi only:
  * piano share can be lower (default 50%; only the piano notes are kept)
  * tempo range is wider (default 40-140 BPM, with the half/double-tempo check)
  * *.mid and *.midi are both read
  * notes are snapped to the 1/12-beat grid ("quantized"), so human-played, slightly off-time files no
    longer get thrown out by the duration check later (use --no-quantize to switch this off)

Files that are already in usable_data are left alone. Nothing in your other data is touched, and
mapping.json is not touched.

Run:   python add_lofi.py --dry-run     (just shows what would be added, and why the rest is rejected)
       python add_lofi.py               (copies the new files into usable_data)
Then:  python events_prep.py            (re-encodes everything, ~10+ min), then python train_events.py

Options: --redo            (re-process lofi files that were added by the OLD strict filter: they are not snapped
                            to the beat grid, so many get dropped later by events_prep. This fixes them.)
         --any-instrument  (ONLY for folders of solo-piano arrangements whose instrument is not labelled as piano:
                            accepts a file only if it has ONE instrument type in total, so band/orchestral
                            files are still rejected; the result is always written as piano)
         --src FOLDER  --min-piano 0.5  --min-bpm 40  --max-bpm 140  --min-notes 40  --no-quantize
"""

import argparse
import csv
import glob
import os
import warnings

import pretty_midi
from tqdm import tqdm

from pre_process import (
    bpm_with_octave_check,
    check_header,
    data_dir3,
    extract_piano_only,
    piano_note_fraction,
    try_repair_with_mido,
    usable_data,
)

warnings.filterwarnings("ignore")
TMP = "./tmp/lofi_repaired"
GRID = 12   # steps per beat


def load(path):
    try:
        return pretty_midi.PrettyMIDI(path), None
    except Exception:
        pass
    if not check_header(path).startswith(b"MThd"):
        return None, "not a valid MIDI file"
    os.makedirs(TMP, exist_ok=True)
    fixed = os.path.join(TMP, os.path.basename(path))
    ok, msg = try_repair_with_mido(path, fixed)
    if not ok:
        return None, msg
    try:
        return pretty_midi.PrettyMIDI(fixed), None
    except Exception as e:
        return None, f"unreadable after repair: {e}"


def quantize(pm, bpm):
    """Snap every note start/end to the nearest 1/12 beat; write with one constant tempo."""
    res = pm.resolution
    q = res / GRID
    out = pretty_midi.PrettyMIDI(initial_tempo=float(bpm), resolution=res)
    inst = pretty_midi.Instrument(program=0)
    for inst_in in pm.instruments:
        for n in inst_in.notes:
            s = round(pm.time_to_tick(n.start) / q)
            e = max(round(pm.time_to_tick(n.end) / q), s + 1)
            inst.notes.append(pretty_midi.Note(
                velocity=n.velocity, pitch=n.pitch,
                start=out.tick_to_time(int(s * q)), end=out.tick_to_time(int(e * q))))
    out.instruments.append(inst)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=data_dir3)
    ap.add_argument("--min-piano", type=float, default=0.5)
    ap.add_argument("--min-bpm", type=float, default=40)
    ap.add_argument("--max-bpm", type=float, default=140)
    ap.add_argument("--min-notes", type=int, default=40)
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--any-instrument", action="store_true",
                    help="skip the piano check; keep all non-drum notes")
    ap.add_argument("--redo", action="store_true",
                    help="also re-process files already in usable_data (snaps them to the beat grid; overwrites those copies)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files = []
    for pat in ("*.mid", "*.midi", "*.MID", "*.MIDI"):
        files += glob.glob(os.path.join(a.src, "**", pat), recursive=True)
    files = sorted(set(files))
    if not files:
        raise SystemExit(f"No MIDI files found under {a.src}")
    print(f"{len(files)} files in {a.src}")

    os.makedirs(usable_data, exist_ok=True)
    rows, counts = [], {}
    def bump(k): return counts.__setitem__(k, counts.get(k, 0) + 1)
    for f in tqdm(files, desc="Lofi scan", unit="file"):
        name = os.path.basename(f)
        dest = os.path.join(usable_data, name)
        if os.path.exists(dest) and not a.redo:
            bump("already in usable_data")
            rows.append((name, "already there", "", ""))
            continue
        pm, err = load(f)
        if pm is None:
            bump("unreadable")
            rows.append((name, "unreadable", err, ""))
            continue
        frac = piano_note_fraction(pm)
        if a.any_instrument:
            progs = {i.program for i in pm.instruments if not i.is_drum and i.notes}
            # solo-instrument files only (e.g. a piano score tagged oddly)
            if len(progs) != 1:
                bump("mixed instruments")
                rows.append((name, "mixed instruments",
                            f"programs {sorted(progs)}", ""))
                continue
            piano = pretty_midi.PrettyMIDI(
                initial_tempo=pm.estimate_tempo() if pm.get_onsets().size > 1 else 120.0)
            merged = pretty_midi.Instrument(program=0)
            for i in pm.instruments:
                if not i.is_drum:
                    merged.notes.extend(i.notes)
            piano.instruments.append(merged)
        elif frac < a.min_piano:
            bump("not enough piano")
            rows.append((name, "not enough piano", f"{frac:.2f}", ""))
            continue
        else:
            piano = extract_piano_only(pm)
        n_notes = sum(len(i.notes) for i in piano.instruments)
        if n_notes < a.min_notes:
            bump("too few notes")
            rows.append((name, "too few notes", n_notes, ""))
            continue
        try:
            raw = piano.estimate_tempo()
        except Exception:
            raw = 0.0
        bpm, ok = bpm_with_octave_check(raw, a.min_bpm, a.max_bpm)
        if not ok:
            bump("tempo out of range")
            rows.append((name, "tempo out of range", f"{raw:.0f} BPM", ""))
            continue
        bump("ADDED")
        rows.append((name, "added", f"piano {frac:.2f}", f"{bpm:.0f} BPM"))
        if not a.dry_run:
            out = piano if a.no_quantize else quantize(piano, bpm)
            out.write(dest)

    print("\nResult:")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<26}{v:>6}")
    os.makedirs("logs", exist_ok=True)
    with open(os.path.join("logs", "lofi_filter_report.csv"), "w", newline="", encoding="utf-8") as fp:
        csv.writer(fp).writerows(
            [("file", "result", "detail", "tempo")] + rows)
    print("Per-file details: logs/lofi_filter_report.csv")
    if a.dry_run:
        print("Dry run - nothing copied. Run again without --dry-run to add the files.")
    else:
        print(
            f"Copied the new files to {usable_data}. Next: python events_prep.py")


if __name__ == "__main__":
    main()
