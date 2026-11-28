# -*- coding: utf-8 -*-
"""
pre_process.py — LOCAL (non-Colab) version.

Run this once (or whenever your source MIDI files / filter thresholds
change). Produces:
    - PREPROCESSED_DATASET_PATH/*.txt   (one encoded file per usable song)
    - SINGLE_FILE_DATASET_PATH          (all songs concatenated, delimited)
    - MAPPING_PATH                      (vocabulary -> int mapping)

train.py (separate file) then just loads those outputs and trains — no need
to re-run MIDI filtering / music21 preprocessing every time you want to
retrain or tweak model hyperparameters.

Expected local folder layout (place your own MIDI files here first):
    ./data/downloaded_midis      (anime, per-file)
    ./data/anime                 (anime, consolidated)
    ./data/lofi                  (lofi)
    ./data/classical_piano       (classical piano)
"""

import glob
import json
import os
import shutil
import warnings

import mido
import music21 as m21
import pretty_midi
from tqdm import tqdm

warnings.filterwarnings(
    "ignore", category=RuntimeWarning, module="pretty_midi")

# ============================================================
# GLOBALS — paths (LOCAL folders, not Google Drive)
# ============================================================
data_dir1 = "./data/downloaded_midis"      # Anime — per-file
data_dir2 = "./data/anime"                 # Anime — consolidated
data_dir3 = "./data/lofi"                  # Lofi
data_dir4 = "./data/classical_piano"       # Classical piano
usable_data = "./data/Training_Anime+LOFI_MIDI"  # final usable data

PIANO_PROGRAMS = set(range(0, 8))  # GM piano family: 0-7
MIN_PIANO_FRACTION = 0.8
MIN_BPM = 50
MAX_BPM = 90

ACCEPTABLE_DURATIONS = [round(i * (1 / 12), 4)
                        for i in range(1, 145)]  # 1/12 grid, 0 to 12.0

TRAINING_DATASET_PATH = usable_data
PREPROCESSED_DATASET_DIR = "preprocessed_dataset"
PREPROCESSED_DATASET_PATH = os.path.join(
    TRAINING_DATASET_PATH, PREPROCESSED_DATASET_DIR)

SINGLE_FILE_DATASET_NAME = "file_dataset.txt"
SINGLE_FILE_DATASET_PATH = os.path.join(
    PREPROCESSED_DATASET_PATH, SINGLE_FILE_DATASET_NAME)

MAPPING_NAME = "mapping.json"
MAPPING_PATH = os.path.join(PREPROCESSED_DATASET_PATH, MAPPING_NAME)

SEQUENCE_LENGTH = 144
SKIP_FILTERING = True

# local temp dirs (equivalent of Colab's /content/repaired, /content/piano_extracted)
REPAIR_DIR = "./tmp/repaired"
EXTRACT_DIR = "./tmp/piano_extracted"

# ============================================================
# STEP 0 — MIDI validity / repair helpers
# ============================================================


def check_header(path):
    with open(path, "rb") as f:
        return f.read(20)


def try_repair_with_mido(path, output_path):
    try:
        mid = mido.MidiFile(path)
    except Exception as e:
        return False, f"mido also failed: {e}"
    try:
        for track in mid.tracks:
            track[:] = [
                msg for msg in track
                if not (msg.type == "key_signature" and getattr(msg, "mode", 0) not in (0, 1))
            ]
        mid.save(output_path)
        return True, "repaired"
    except Exception as e:
        return False, f"repair save failed: {e}"


def piano_note_fraction(pm):
    piano_notes, total_notes = 0, 0
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        n = len(inst.notes)
        total_notes += n
        if inst.program in PIANO_PROGRAMS:
            piano_notes += n
    return piano_notes / total_notes if total_notes else 0.0


def extract_piano_only(pm):
    piano_out = pretty_midi.PrettyMIDI(initial_tempo=pm.estimate_tempo())
    merged = pretty_midi.Instrument(program=0)
    for inst in pm.instruments:
        if not inst.is_drum and inst.program in PIANO_PROGRAMS:
            merged.notes.extend(inst.notes)
    piano_out.instruments.append(merged)
    return piano_out


def bpm_with_octave_check(bpm, min_bpm, max_bpm):
    if min_bpm <= bpm <= max_bpm:
        return bpm, True
    half = bpm / 2
    if min_bpm <= half <= max_bpm:
        return half, True
    double = bpm * 2
    if min_bpm <= double <= max_bpm:
        return double, True
    return bpm, False

# ============================================================
# STEP 1 — filter for piano-dominant files, extract piano-only versions
# ============================================================


def filter_piano(file_list, min_piano_fraction=MIN_PIANO_FRACTION,
                 repair_dir=REPAIR_DIR, extract_dir=EXTRACT_DIR):
    os.makedirs(repair_dir, exist_ok=True)
    os.makedirs(extract_dir, exist_ok=True)

    piano_files = []
    not_piano = []
    unusable = []

    for f in tqdm(file_list, desc="Step 1/4  piano filter", unit="file"):
        pm = None
        try:
            pm = pretty_midi.PrettyMIDI(f)
        except Exception:
            header = check_header(f)
            if not header.startswith(b"MThd"):
                unusable.append((f, "not a valid MIDI file"))
                continue
            repaired_path = os.path.join(repair_dir, os.path.basename(f))
            ok, msg = try_repair_with_mido(f, repaired_path)
            if not ok:
                unusable.append((f, msg))
                continue
            try:
                pm = pretty_midi.PrettyMIDI(repaired_path)
            except Exception as e:
                unusable.append((f, f"still fails after repair: {e}"))
                continue

        fraction = piano_note_fraction(pm)
        if fraction < min_piano_fraction:
            not_piano.append((f, round(fraction, 2)))
            continue

        piano_pm = extract_piano_only(pm)
        extracted_path = os.path.join(extract_dir, os.path.basename(f))
        piano_pm.write(extracted_path)
        piano_files.append((f, extracted_path, round(fraction, 2)))

    print("STEP 1 — Piano filter:")
    print(f"  Piano-dominant: {len(piano_files)}")
    print(f"  Not piano-dominant (dropped): {len(not_piano)}")
    print(f"  Unusable: {len(unusable)}")

    return piano_files, not_piano, unusable

# ============================================================
# STEP 2 — BPM filter
# ============================================================


def filter_bpm(piano_files, min_bpm=MIN_BPM, max_bpm=MAX_BPM):
    usable = []
    out_of_tempo = []

    for orig_f, extracted_path, fraction in tqdm(piano_files, desc="Step 2/4  BPM filter", unit="file"):
        pm = pretty_midi.PrettyMIDI(extracted_path)
        raw_bpm = pm.estimate_tempo()
        corrected_bpm, in_range = bpm_with_octave_check(
            raw_bpm, min_bpm, max_bpm)

        if in_range:
            usable.append((extracted_path, corrected_bpm))
        else:
            out_of_tempo.append((extracted_path, raw_bpm))

    print("\nSTEP 2 — BPM filter (on piano-dominant files only):")
    print(f"  In tempo range: {len(usable)}")
    print(f"  Out of tempo range: {len(out_of_tempo)}")

    return usable, out_of_tempo


def copy_usable(usable, dest_folder=usable_data, dry_run=False):
    os.makedirs(dest_folder, exist_ok=True)
    for f, bpm in usable:
        dest = os.path.join(dest_folder, os.path.basename(f))
        if dry_run:
            print(f"[DRY RUN] Would copy: {f} -> {dest}")
        else:
            shutil.copy(f, dest)
    print(
        f"\n{'Would copy' if dry_run else 'Copied'} {len(usable)} files to {dest_folder}")


def run_midi_filtering():
    files_dir1 = glob.glob(os.path.join(
        data_dir1, "**", "*.mid"), recursive=True)
    files_dir2 = glob.glob(os.path.join(
        data_dir2, "**", "*.mid"), recursive=True)
    files_dir3 = glob.glob(os.path.join(
        data_dir3, "**", "*.mid"), recursive=True)
    files_dir4 = glob.glob(os.path.join(
        data_dir4, "**", "*.mid"), recursive=True)
    all_files = files_dir1 + files_dir2 + files_dir3 + files_dir4
    print(f"Found {len(files_dir1)} in data_dir1, {len(files_dir2)} in data_dir2, "
          f"{len(files_dir3)} in data_dir3, {len(files_dir4)} in data_dir4\n")

    piano_files, not_piano, unusable = filter_piano(all_files)
    usable, out_of_tempo = filter_bpm(piano_files)

    total_notes = 0
    for f, _ in tqdm(usable, desc="Counting notes", unit="file"):
        pm = pretty_midi.PrettyMIDI(f)
        total_notes += sum(len(inst.notes) for inst in pm.instruments)
    print(f"\nTotal notes across dataset: {total_notes}")

    copy_usable(usable, usable_data, dry_run=False)

# ============================================================
# STEP 3 — music21-based preprocessing: duration filter, transpose, encode
# ============================================================


def load_songs_in_midi(dataset_path, exclude_dirs=None):
    if exclude_dirs is None:
        exclude_dirs = []

    midi_paths = []
    for path, subdirs, files in os.walk(dataset_path):
        subdirs[:] = [d for d in subdirs if d not in exclude_dirs]
        for file in files:
            if file.lower().endswith((".mid", ".midi")):
                midi_paths.append(os.path.join(path, file))

    songs = []
    for midi_path in tqdm(midi_paths, desc="Step 3/4  loading (music21)", unit="song"):
        songs.append(m21.converter.parse(midi_path))
    return songs


def has_acceptable_durations(song, acceptable_durations, tolerance=4):
    rounded_acceptable = set(round(d, tolerance) for d in acceptable_durations)
    for note in song.flatten().notesAndRests:
        q_rounded = round(float(note.duration.quarterLength), tolerance)
        if q_rounded not in rounded_acceptable:
            return False
    return True


def transpose(song):
    """Transposes song to C major / A minor, using detected key directly."""
    key = song.analyze("key")

    if key.mode == "major":
        interval = m21.interval.Interval(key.tonic, m21.pitch.Pitch("C"))
    elif key.mode == "minor":
        interval = m21.interval.Interval(key.tonic, m21.pitch.Pitch("A"))
    else:
        return None  # unexpected mode — skip this song

    return song.transpose(interval)


def encode_song(song, time_step=1 / 12):
    """Offset-aware, monophonic 'skyline' encoding: at every 1/12-quarter step
    keep the highest pitch sounding. '_' = same note still held, 'r' = silence."""
    notes = []  # (start_step, end_step, midi_pitch)
    for ev in song.flatten().notes:          # Note and Chord objects, with real offsets
        start = round(float(ev.offset) / time_step)
        end = round(
            (float(ev.offset) + float(ev.duration.quarterLength)) / time_step)
        end = max(end, start + 1)
        for p in ev.pitches:
            notes.append((start, end, p.midi))
    if not notes:
        return ""

    total = max(e for _, e, _ in notes)
    # highest pitch sounding at each step
    top = [None] * total
    onsets = set()                           # (step, pitch) where a note actually starts
    for start, end, pitch in notes:
        onsets.add((start, pitch))
        for t in range(start, end):
            if top[t] is None or pitch > top[t]:
                top[t] = pitch

    encoded = []
    for t in range(total):
        p = top[t]
        if p is None:
            encoded.append("r")
        elif t > 0 and top[t - 1] == p and (t, p) not in onsets:
            encoded.append("_")
        else:
            encoded.append(p)
    return " ".join(map(str, encoded))


def preprocess(dataset_path, preprocessed_path, exclude_name):
    print("Loading songs...")
    songs = load_songs_in_midi(dataset_path, exclude_dirs=[exclude_name])
    print(f"Loaded {len(songs)} songs.")

    os.makedirs(preprocessed_path, exist_ok=True)

    skipped_duration = 0
    skipped_transpose = 0
    saved = 0

    for i, song in enumerate(tqdm(songs, desc="Step 4/4  encode", unit="song")):
        if not has_acceptable_durations(song, ACCEPTABLE_DURATIONS):
            skipped_duration += 1
            continue

        transposed = transpose(song)
        if transposed is None:
            skipped_transpose += 1
            continue

        encoded_song = encode_song(transposed)

        save_path = os.path.join(preprocessed_path, f"{i}.txt")
        with open(save_path, "w") as fp:
            fp.write(encoded_song)
        saved += 1

    print(f"\nDone. Saved: {saved}, skipped (duration): {skipped_duration}, "
          f"skipped (transpose): {skipped_transpose}, total: {len(songs)}")
    return saved

# ============================================================
# STEP 4 — single-file dataset + vocabulary mapping
# ============================================================


def load(file_path):
    with open(file_path, "r") as fp:
        return fp.read()


def create_single_file_dataset(dataset_path, file_dataset_path, sequence_length):
    new_song_delimiter = "/ " * sequence_length
    songs = ""

    for path, _, files in os.walk(dataset_path):
        for file in files:
            if file in (os.path.basename(file_dataset_path), MAPPING_NAME):
                continue
            if not file.endswith(".txt"):
                continue
            file_path = os.path.join(path, file)
            song = load(file_path)
            songs = songs + song + new_song_delimiter

    songs = songs[:-len(new_song_delimiter)]

    with open(file_dataset_path, "w") as fp:
        fp.write(songs)

    return songs


def create_mapping(songs, mapping_path):
    mappings = {}
    songs_list = songs.split()
    vocabulary = sorted(set(songs_list))

    for i, symbol in enumerate(vocabulary):
        mappings[symbol] = i

    with open(mapping_path, "w") as fp:
        json.dump(mappings, fp, indent=4)

    return len(vocabulary)


def clear_stale_preprocessed_output(preprocessed_path):
    if os.path.isdir(preprocessed_path):
        shutil.rmtree(preprocessed_path)
        print(f"Cleared stale output in {preprocessed_path}")
    os.makedirs(preprocessed_path, exist_ok=True)


# ============================================================
# Run full preprocessing pipeline
# ============================================================
if __name__ == "__main__":
    # Step A: filter raw MIDI (anime x2, lofi, classical piano) into a
    # clean, piano-dominant, tempo-matched set
    if not SKIP_FILTERING:
        run_midi_filtering()
    else:
        print("SKIP_FILTERING=True: reusing files already in usable_data")

    # Step B: clear any stale output from a previous preprocessing run
    clear_stale_preprocessed_output(PREPROCESSED_DATASET_PATH)

    # Step C: music21 preprocessing -> single-file dataset + mapping.json
    exclude_name = os.path.basename(PREPROCESSED_DATASET_PATH)
    preprocess(TRAINING_DATASET_PATH, PREPROCESSED_DATASET_PATH, exclude_name)
    songs = create_single_file_dataset(
        PREPROCESSED_DATASET_PATH, SINGLE_FILE_DATASET_PATH, SEQUENCE_LENGTH)
    vocab_size = create_mapping(songs, MAPPING_PATH)

    print(f"\nPreprocessing complete. Vocabulary size: {vocab_size}")
    print(f"Single-file dataset: {SINGLE_FILE_DATASET_PATH}")
    print(f"Mapping: {MAPPING_PATH}")
    print("\nRun train.py next — it reads these outputs directly, "
          "no need to re-run this script unless your source data or filters change.")
