# -*- coding: utf-8 -*-
"""
make_groups.py — splits your already-filtered MIDI files (usable_data) by SOURCE
(anime / lofi / classical) so you can fine-tune on just the style you want.

It does NOT touch mapping.json or your combined file_dataset.txt, so your trained
model stays valid. It writes:
    <preprocessed_dataset>/groups/<group>/<n>.txt      one encoded song per file
    <preprocessed_dataset>/file_dataset_<group>.txt    that group's songs, joined

and prints a table showing how the groups differ (busier? higher? more rests?).

Run:   python make_groups.py
"""

import glob
import json
import os
from collections import defaultdict

import music21 as m21
import numpy as np
from tqdm import tqdm

from pre_process import (
    ACCEPTABLE_DURATIONS,
    MAPPING_PATH,
    PREPROCESSED_DATASET_PATH,
    SEQUENCE_LENGTH,
    data_dir1,
    data_dir2,
    data_dir3,
    data_dir4,
    encode_song,
    has_acceptable_durations,
    transpose,
    usable_data,
)

# which source folders belong to which group (edit if you like)
GROUPS = {
    "anime_only": [data_dir2],
    "downloaded": [data_dir1],
    "lofi": [data_dir3],
    "classical": [data_dir4],
}

# joins songs with a start/stop marker. Note the leading space: without it the last
# symbol of a song gets glued to the first "/" (e.g. "_/"), creating junk tokens.
SONG_DELIMITER = " " + "/ " * SEQUENCE_LENGTH


def build_source_index():
    index = {}
    for group, dirs in GROUPS.items():
        for d in dirs:
            for pattern in ("*.mid", "*.midi"):
                for p in glob.glob(os.path.join(d, "**", pattern), recursive=True):
                    index.setdefault(os.path.basename(p), group)
    return index


def list_usable_midis():
    skip = os.path.basename(PREPROCESSED_DATASET_PATH)
    paths = []
    for path, subdirs, files in os.walk(usable_data):
        subdirs[:] = [d for d in subdirs if d != skip]
        for f in files:
            if f.lower().endswith((".mid", ".midi")):
                paths.append(os.path.join(path, f))
    return sorted(paths)


def describe(songs):
    """songs: list of token lists. Returns summary numbers."""
    steps = sum(len(s) for s in songs)
    toks = [t for s in songs for t in s]
    onsets = [t for t in toks if t not in ("_", "r")]
    lengths, run = [], 0
    for t in toks:
        if t not in ("_", "r"):
            if run:
                lengths.append(run)
            run = 1
        elif t == "_" and run:
            run += 1
        else:
            if run:
                lengths.append(run)
            run = 0
    if run:
        lengths.append(run)
    return {
        "songs": len(songs), "steps": steps,
        "hold": toks.count("_") / max(steps, 1), "rest": toks.count("r") / max(steps, 1),
        "density": len(onsets) / max(steps, 1),
        "median_note": float(np.median(lengths)) if lengths else 0.0,
        "mean_pitch": float(np.mean([int(t) for t in onsets])) if onsets else 0.0,
    }


def main():
    source_of = build_source_index()
    midis = list_usable_midis()
    print(f"{len(midis)} usable MIDI files, {len(source_of)} source files indexed")

    by_group = defaultdict(list)
    unmatched = skipped = 0
    for p in tqdm(midis, desc="Encoding by source", unit="song"):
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
        if text:
            by_group[group].append(text)
    print(
        f"skipped (duration/key/parse): {skipped}, not found in any source folder: {unmatched}")

    with open(MAPPING_PATH) as fp:
        mapping = json.load(fp)

    print(f"\n{'group':<10}{'songs':>6}{'steps':>10}{'hold':>7}{'rest':>7}{'notes/step':>12}{'med.note':>10}{'avg pitch':>11}")
    for group, texts in by_group.items():
        out_dir = os.path.join(PREPROCESSED_DATASET_PATH, "groups", group)
        os.makedirs(out_dir, exist_ok=True)
        for old in glob.glob(os.path.join(out_dir, "*.txt")):
            os.remove(old)
        for i, t in enumerate(texts):
            with open(os.path.join(out_dir, f"{i}.txt"), "w") as fp:
                fp.write(t)
        with open(os.path.join(PREPROCESSED_DATASET_PATH, f"file_dataset_{group}.txt"), "w") as fp:
            fp.write(SONG_DELIMITER.join(texts))

        d = describe([t.split() for t in texts])
        unknown = {tok for t in texts for tok in t.split()} - set(mapping)
        print(f"{group:<10}{d['songs']:>6}{d['steps']:>10,}{d['hold']:>7.0%}{d['rest']:>7.0%}"
              f"{d['density']:>12.3f}{d['median_note']:>10.0f}{d['mean_pitch']:>11.1f}"
              + (f"   (!) {len(unknown)} tokens not in mapping.json" if unknown else ""))

    print("\n12 steps = 1 beat. 'notes/step' is how busy the music is; 'med.note' is the typical note length in steps.")


if __name__ == "__main__":
    main()
