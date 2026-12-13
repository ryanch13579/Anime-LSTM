# -*- coding: utf-8 -*-
"""
events_prep.py - turns your already-filtered MIDI files into NOTE EVENTS for the new model.

The old model read the music one 1/12-beat step at a time ("60 _ _ _ _ _ 62 _ ..."), so 144 tokens
were only 3 bars. Here every token is a whole event: (pitch or rest, duration in steps), so the
same 96 tokens cover roughly 10+ bars. This follows the idea in the LoFi-music-generator project:
separate small vocabularies for pitch and duration instead of one token that mixes everything.

It reuses your existing code: the same filtered MIDIs (usable_data), the same duration check, the same
transposition to C major / A minor, the same skyline encoder and the same group split from
make_groups.py (so make_groups.py must be the version with your groups).

Run:   python events_prep.py
Writes <preprocessed_dataset>/events/events_dataset.json and prints how the real data behaves, so you
can compare the generator's output to it.
"""

import json
import os
from collections import Counter, defaultdict

import music21 as m21
import numpy as np
from tqdm import tqdm

from make_groups import build_source_index, list_usable_midis
from pre_process import (
    ACCEPTABLE_DURATIONS,
    PREPROCESSED_DATASET_PATH,
    encode_song,
    has_acceptable_durations,
    transpose,
)

OUT_DIR = os.path.join(PREPROCESSED_DATASET_PATH, "events")
OUT_PATH = os.path.join(OUT_DIR, "events_dataset.json")

# longest event kept, in steps (96 = 8 beats); longer is clipped
MAX_DUR = 96
# a duration must occur this often to get its own token (others snap to the nearest)
MIN_DUR_COUNT = 40
MIN_EVENTS = 12      # skip songs shorter than this
BAR = 48              # steps per 4/4 bar


def steps_to_events(text):
    """'60 _ _ r r 62 _' -> [['60', 3], ['r', 2], ['62', 2]]"""
    events = []
    for tok in text.split():
        if tok == "_":
            if events:
                events[-1][1] += 1
        elif tok == "r":
            if events and events[-1][0] == "r":
                events[-1][1] += 1
            else:
                events.append(["r", 1])
        else:
            events.append([tok, 1])
    for e in events:
        e[1] = min(e[1], MAX_DUR)
    return events


def describe(songs):
    """songs: list of event lists. Returns a few numbers that describe how the music behaves."""
    notes = [d for s in songs for p, d in s if p != "r"]
    rests = [d for s in songs for p, d in s if p == "r"]
    onsets_on_beat = total_onsets = 0
    for s in songs:
        t = 0
        for p, d in s:
            if p != "r":
                total_onsets += 1
                onsets_on_beat += (t % 12 == 0)
            t += d
    total = sum(notes) + sum(rests)
    return {
        "songs": len(songs), "events": sum(len(s) for s in songs),
        "note_median": float(np.median(notes)) if notes else 0.0,
        "note_p95": float(np.percentile(notes, 95)) if notes else 0.0,
        "rest_share": sum(rests) / max(total, 1),
        "on_beat": onsets_on_beat / max(total_onsets, 1),
        "mean_pitch": float(np.mean([int(p) for s in songs for p, _ in s if p != "r"])) if notes else 0.0,
    }


def main():
    source_of = build_source_index()
    midis = list_usable_midis()
    print(f"{len(midis)} usable MIDI files, {len(source_of)} source files indexed")

    by_group = defaultdict(list)
    skipped = unmatched = 0
    for p in tqdm(midis, desc="Encoding events", unit="song"):
        group = source_of.get(os.path.basename(p))
        if group is None:
            unmatched += 1
            continue
        try:
            song = m21.converter.parse(p)
            if not has_acceptable_durations(song, ACCEPTABLE_DURATIONS):
                skipped += 1
                continue
            song = transpose(song)
            if song is None:
                skipped += 1
                continue
            text = encode_song(song)
        except Exception:
            skipped += 1
            continue
        events = steps_to_events(text) if text else []
        if len(events) >= MIN_EVENTS:
            by_group[group].append(events)
    print(
        f"skipped (duration/key/parse/too short): {skipped}, not found in any source folder: {unmatched}")
    if not by_group:
        raise SystemExit(
            "No songs were encoded. Check that make_groups.py and pre_process.py paths are right.")

    # duration vocabulary: durations that are common enough; everything else snaps to the nearest one
    counts = Counter(d for songs in by_group.values()
                     for s in songs for _, d in s)
    keep = sorted(d for d, c in counts.items() if c >= MIN_DUR_COUNT)
    if not keep:
        keep = sorted(d for d, _ in counts.most_common(16))
    arr = np.array(keep)
    snap = {d: int(arr[np.argmin(np.abs(arr - d))]) for d in counts}
    covered = sum(c for d, c in counts.items()
                  if d in set(keep)) / sum(counts.values())
    print(f"\n{len(keep)} duration tokens (steps): {keep}")
    print(f"{covered:.1%} of events use one of them exactly; the rest snap to the nearest")

    pitches = sorted({int(p) for songs in by_group.values()
                     for s in songs for p, _ in s if p != "r"})

    data = {"durations": keep, "pitches": pitches, "groups": {}}
    for g, songs in by_group.items():
        data["groups"][g] = [[[p, snap[d]] for p, d in s] for s in songs]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_PATH, "w") as fp:
        json.dump(data, fp)

    print(f"\n{'group':<12}{'songs':>6}{'events':>9}{'note med':>10}{'note p95':>10}{'rest %':>8}{'on-beat %':>11}{'avg pitch':>11}")
    for g, songs in data["groups"].items():
        d = describe(songs)
        print(f"{g:<12}{d['songs']:>6}{d['events']:>9,}{d['note_median']:>10.0f}{d['note_p95']:>10.0f}"
              f"{d['rest_share']:>8.0%}{d['on_beat']:>11.0%}{d['mean_pitch']:>11.1f}")
    print("\n'note med/p95' = note length in steps (12 steps = 1 beat); 'rest %' = share of time in rests;")
    print("'on-beat %' = share of notes that start exactly on a beat.")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
