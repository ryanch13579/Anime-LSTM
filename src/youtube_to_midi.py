#!/usr/bin/env python3
"""
youtube_to_midi.py  -  turn full lofi tracks (audio) into beat-quantized piano MIDI
for the event-based LSTM.  Run from the project root:

    python src/youtube_to_midi.py --tracks tracks.txt --list          # just check the parsing
    python src/youtube_to_midi.py --tracks tracks.txt --only 1-3      # test on 3 tracks first
    python src/youtube_to_midi.py --tracks tracks.txt                 # everything

tracks.txt = the pasted timestamp list, one track per line, e.g.
    [0:00](https://www.youtube.com/watch?v=9kzE8isXlQY) Do More Say Less
    [2:17](https://www.youtube.com/watch?v=9kzE8isXlQY&t=137s) Action Speaks The Beat
(plain "2:17 Title" lines work too; then give --url).

Local audio instead of YouTube:   --audio-dir some_folder   (each file = one track)

What it does for every track
  1. downloads the video's audio once (yt-dlp), cuts each track out with ffmpeg
  2. finds the beat grid on the full mix (drums help), fits ONE constant tempo,
     folds it into 55-105 BPM, and finds where bar 1 starts (kick + chord changes)
  3. removes drum hits (harmonic/percussive split) and transcribes with Spotify's
     Basic Pitch, as ONE piano track (program 0)
  4. snaps every note to the 1/12-beat grid the training code uses
  5. writes data/lofi/youtube/NN_title.mid, then DELETES the audio it downloaded

Install once (Python 3.13 needs the --no-deps trick, basic-pitch pins old libs):
    pip install yt-dlp imageio-ffmpeg librosa soundfile pretty_midi onnxruntime mir_eval resampy scipy typing_extensions
    pip install --no-deps basic-pitch

Honest limits: it transcribes whatever tonal sound is in the mix as "piano"
(rhodes, guitar, pads, bass are all taken as piano notes).  Piano-led tracks
work best; listen to a few outputs before training on all of them.
Keep the sources file (SOURCES.txt) - CC BY needs attribution - and keep the
data/models private unless the licence says otherwise.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
STEPS = 12            # steps per beat (same grid as the training code)
BAR = 4 * STEPS       # 48 steps


# --------------------------------------------------------------------------- tracks file
def parse_time(s):
    secs = 0
    for p in s.split(":"):
        secs = secs * 60 + int(p)
    return secs


LINK_RE = re.compile(
    r"^\s*\[?\s*\[(\d+(?::\d{1,2}){1,2})\]\((https?://[^)\s]+)\)\s*\]?\s*(.*)$")
PLAIN_RE = re.compile(r"^\s*(\d+(?::\d{1,2}){1,2})\s+[-–—:]?\s*(.+)$")


def parse_tracks(path):
    tracks, url = [], None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINK_RE.match(line)
        if m:
            t, u, title = m.groups()
            url = url or u
        else:
            m = PLAIN_RE.match(line)
            if not m:
                continue
            t, title = m.groups()
        title = title.strip() or f"track {len(tracks) + 1}"
        tracks.append((parse_time(t), title))
    if url:
        v = re.search(r"[?&]v=([\w-]{11})", url)
        if v:
            url = "https://www.youtube.com/watch?v=" + v.group(1)
    tracks.sort(key=lambda x: x[0])
    return tracks, url


def parse_only(spec, n):
    if not spec:
        return set(range(1, n + 1))
    out = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return out


# --------------------------------------------------------------------------- tools
def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit(
            "ffmpeg not found. Run:  pip install imageio-ffmpeg   (or install ffmpeg)")


def cut_segment(ffmpeg, src, start, dur, out_wav):
    """mono 22.05 kHz wav of src[start:start+dur] (dur=None -> to the end)"""
    cmd = [ffmpeg, "-y", "-loglevel", "error",
           "-ss", f"{start:.3f}", "-i", str(src)]
    if dur:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-ac", "1", "-ar", str(SR), str(out_wav)]
    subprocess.run(cmd, check=True)


def media_duration(ffmpeg, path):
    r = subprocess.run([ffmpeg, "-i", str(path)],
                       capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
    if not m:
        sys.exit(f"could not read the length of {path}")
    h, mi, se = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(se)


def download_audio(url, folder, ffmpeg, args):
    try:
        import yt_dlp
    except ImportError:
        sys.exit("pip install yt-dlp")
    folder.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": str(folder / "full.%(ext)s"),
        "noplaylist": True,
        "ffmpeg_location": ffmpeg,
        "quiet": False,
    }
    if args.cookies_from_browser:
        opts["cookiesfrombrowser"] = (args.cookies_from_browser,)
    if args.cookies:
        opts["cookiefile"] = args.cookies
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(info))
    except Exception as e:      # noqa
        shutil.rmtree(folder, ignore_errors=True)
        sys.exit(
            f"\nYouTube refused the download:\n  {str(e)[:300]}\n\n"
            "Fixes, in order:\n"
            "  1. pip install -U yt-dlp\n"
            "  2. be signed in to YouTube in Firefox, close it, then add   --cookies-from-browser firefox\n"
            "     (Edge/Chrome:  --cookies-from-browser edge   - Chrome often fails on Windows)\n"
            "  3. most reliable: download the audio yourself with any tool (or save it from the browser),\n"
            "     then run with   --audio-file C:\\path\\to\\audio.m4a   - the timestamps still come from tracks.txt")
    if not path.exists():
        cands = list(folder.glob("full.*"))
        if not cands:
            sys.exit("download failed - no audio file found")
        path = cands[0]
    return path, info


def load_bp_model():
    import basic_pitch
    from basic_pitch.inference import Model
    d = os.path.join(os.path.dirname(basic_pitch.__file__),
                     "saved_models", "icassp_2022")
    err = None
    for name in ("nmp.onnx", "nmp.tflite", "nmp"):          # onnx first: works without TF pins
        p = os.path.join(d, name)
        if os.path.exists(p):
            try:
                return Model(p)
            except Exception as e:      # noqa
                err = e
    sys.exit(
        f"could not load the Basic Pitch model ({err}). Is onnxruntime installed?")


# --------------------------------------------------------------------------- beats
def sample_env(env, times):
    fr = np.round(np.asarray(times) * SR / HOP).astype(int)
    fr = np.clip(fr, 2, len(env) - 3)
    return np.max(np.stack([env[fr + d] for d in (-2, -1, 0, 1, 2)]), axis=0)


def beat_sync_chroma(chroma, edges):
    fr = np.clip(np.round(np.asarray(edges) * SR /
                 HOP).astype(int), 0, chroma.shape[1] - 1)
    out = []
    for a, b in zip(fr[:-1], fr[1:]):
        out.append(chroma[:, a:max(b, a + 1)].mean(axis=1))
    return np.array(out)


def analyse_beats(y, y_h, args):
    """returns dict(period, bar0, bpm, ...) or (None, reason)"""
    import librosa
    dur = len(y) / SR
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    _, bf = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP,
                                    start_bpm=args.start_bpm, tightness=100)
    bt = librosa.frames_to_time(bf, sr=SR, hop_length=HOP)
    if len(bt) < 16:
        return None, "too few beats found"
    p0 = float(np.median(np.diff(bt)))
    # count beats from gaps, no drift
    k = np.concatenate(
        [[0], np.cumsum(np.maximum(1, np.round(np.diff(bt) / p0)))])
    a, b = np.polyfit(k, bt, 1)
    for _ in range(4):                                   # robust straight-line fit
        res = bt - (a * k + b)
        keep = np.abs(res) < 0.12 * a
        if keep.sum() < 16:
            break
        a, b = np.polyfit(k[keep], bt[keep], 1)
    inlier = float(np.mean(np.abs(bt - (a * k + b)) < 0.12 * a))
    period, t0 = float(a), float(b)

    mult = 0                                             # fold tempo into a sane range
    for _ in range(4):
        bpm = 60 / period
        if bpm > args.max_bpm:
            period *= 2
            mult += 1
        elif bpm < args.min_bpm:
            period /= 2
            mult -= 1
        else:
            break
    bpm = 60 / period
    if mult > 0:                                         # tempo was halved: beat parity is unknown
        orig_period = period / 2 ** mult
        origins = [t0 + e * orig_period for e in range(2 ** mult)]
    else:
        origins = [t0]

    low = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, fmax=200)
    chroma = librosa.feature.chroma_stft(y=y_h, sr=SR, hop_length=HOP)

    best = None
    scores_all = []
    for o in origins:
        nb = int((dur - o) / period) - 1
        if nb < 16:
            continue
        g = o + period * np.arange(nb + 1)
        lo = sample_env(low, g[:-1])
        ch = beat_sync_chroma(chroma, g)
        nov = np.zeros(nb)
        a_, b_ = ch[1:], ch[:-1]
        cos = (a_ * b_).sum(1) / (np.linalg.norm(a_, axis=1)
                                  * np.linalg.norm(b_, axis=1) + 1e-9)
        nov[1:] = 1 - cos
        j = np.arange(nb)
        for ph in range(4):
            idx = (j % 4) == ph
            z = 0.0
            for f in (lo, nov):
                z += (f[idx].mean() - f.mean()) / (f.std() + 1e-9)
            scores_all.append(z)
            if best is None or z > best[0]:
                best = (z, o, ph)
    if best is None:
        return None, "track too short for a beat grid"
    scores_all = sorted(scores_all, reverse=True)
    margin = float(scores_all[0] - scores_all[1]
                   ) if len(scores_all) > 1 else 0.0
    _, o, ph = best
    bar0 = o + ph * period
    gg = o + period * np.arange(int((dur - o) / period))
    salience = float(sample_env(env, gg).mean() / (env.mean() + 1e-9))
    return dict(period=period, bar0=bar0, bpm=bpm, mult=mult, inlier=inlier,
                salience=salience, margin=margin), ""


# --------------------------------------------------------------------------- transcription + quantize
def drop_overtones(notes, min_src_pitch, tol=0.06, ratio=0.85):
    """a quieter note that starts together with a louder one 12 or 19 semitones below
    it (the loud one must be above the bass range) is usually an overtone ghost"""
    notes = sorted(notes)
    keep = []
    n = len(notes)
    for i, (s, e, p, amp) in enumerate(notes):
        ghost = False
        # same-onset neighbours, earlier in the list
        for j in range(i - 1, -1, -1):
            if s - notes[j][0] > tol:
                break
            if notes[j][2] in (p - 12, p - 19) and notes[j][2] >= min_src_pitch and amp < ratio * notes[j][3]:
                ghost = True
                break
        if not ghost:
            for j in range(i + 1, n):
                if notes[j][0] - s > tol:
                    break
                if notes[j][2] in (p - 12, p - 19) and notes[j][2] >= min_src_pitch and amp < ratio * notes[j][3]:
                    ghost = True
                    break
        if not ghost:
            keep.append((s, e, p, amp))
    return keep


def transcribe(wav_path, model, args):
    from basic_pitch.inference import predict
    from librosa import midi_to_hz
    # look an octave lower so bass overtones can be spotted
    low = max(24, args.min_pitch - 12)
    _, _, notes = predict(
        str(wav_path), model,
        onset_threshold=args.onset_threshold, frame_threshold=args.frame_threshold,
        minimum_note_length=args.min_note_ms,
        minimum_frequency=float(midi_to_hz(low)),
        maximum_frequency=float(midi_to_hz(args.max_pitch + 12)))
    out = []
    for s, e, p, amp, *_ in notes:
        if amp >= args.min_amp:
            out.append((float(s), float(e), int(p), float(amp)))
    if not args.keep_overtones:
        out = drop_overtones(out, args.min_pitch)
    return [n for n in out if args.min_pitch <= n[2] <= args.max_pitch]


STEP_PRIOR = {0: 4.0, 6: 2.5, 3: 1.5, 9: 1.5, 4: 1.5, 8: 2.0, 2: 0.7, 10: 0.7,
              1: 0.4, 5: 0.4, 7: 0.4, 11: 0.4}


def fit_offset(u, w):
    """beat trackers are tens of ms off.  1) sub-step: circular mean of the note
    onsets against the step grid.  2) whole-step: which shift puts most onsets on
    beats / eighths / triplets.  Returns the shift to subtract from u (in steps)."""
    u = np.asarray(u, float)
    z = (w * np.exp(2j * np.pi * u)).sum() / (w.sum() + 1e-9)
    delta = float(np.angle(z) / (2 * np.pi)) if abs(z) > 0.25 else 0.0
    v = u - delta
    best, best_c = -1.0, 0
    for c in (-2, -1, 0, 1, 2):
        pos = np.round(v + c).astype(int) % STEPS
        sc = float((w * np.array([STEP_PRIOR[p] for p in pos])).sum())
        if sc > best:
            best, best_c = sc, c
    return delta - best_c, abs(z)


def quantize(notes, beat):
    sps = STEPS / beat["period"]
    if not notes:
        return [], {}
    u = np.array([(s - beat["bar0"]) * sps for s, _, _, _ in notes])
    w = np.array([a for _, _, _, a in notes])
    shift, strength = fit_offset(u, w)
    q = []
    for (s, e, p, amp), uu in zip(notes, u):
        ss = int(round(uu - shift))
        ee = int(round((e - beat["bar0"]) * sps - shift))
        if ee - ss < 2:
            ee = ss + 2
        q.append([ss, ee, p, amp])
    dbg = {"grid_shift_steps": round(shift, 2), "grid_fit": round(strength, 2)}
    if not q:
        return [], dbg
    # drop leading silence, whole bars only
    shift = (min(n[0] for n in q) // BAR) * BAR
    for n in q:
        n[0] -= shift
        n[1] -= shift
    q.sort(key=lambda n: (n[2], n[0]))
    merged = []                                          # same pitch may not overlap
    for n in q:
        if merged and merged[-1][2] == n[2] and n[0] < merged[-1][1]:
            if n[0] - merged[-1][0] >= 2:
                merged[-1][1] = n[0]
            else:
                merged[-1][1] = max(merged[-1][1], n[1])
                merged[-1][3] = max(merged[-1][3], n[3])
                continue
        merged.append(n)
    merged = [n for n in merged if n[1] - n[0] >= 2]
    merged.sort(key=lambda n: (n[0], n[2]))
    return merged, dbg


def write_midi(qnotes, bpm, path):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    inst = pretty_midi.Instrument(program=0, name="Piano")
    sec = 60.0 / bpm / STEPS
    for s, e, p, amp in qnotes:
        inst.notes.append(pretty_midi.Note(velocity=int(np.clip(30 + amp * 80, 25, 110)),
                                           pitch=int(p), start=s * sec, end=e * sec))
    pm.instruments.append(inst)
    pm.write(str(path))


# --------------------------------------------------------------------------- one track
def process_track(seg_wav, out_mid, model, args, tmp):
    import librosa
    import soundfile as sf
    y, _ = librosa.load(str(seg_wav), sr=SR, mono=True)
    if len(y) / SR < 20:
        return dict(status="skip", note="shorter than 20 s")
    if args.hpss_margin > 0:
        y_h = librosa.effects.harmonic(y, margin=args.hpss_margin)
    else:
        y_h = y
    beat, why = analyse_beats(y, y_h, args)
    if beat is None:
        return dict(status="reject", note=why)
    info = dict(bpm=round(beat["bpm"], 1), mult=beat["mult"], inlier=round(beat["inlier"], 2),
                salience=round(beat["salience"], 2), margin=round(beat["margin"], 2))
    if beat["inlier"] < args.min_inlier:
        return dict(status="reject", note="tempo not constant (beats do not sit on one grid)", **info)
    if beat["salience"] < args.min_salience:
        return dict(status="reject", note="no clear beat", **info)
    h_wav = Path(tmp) / "harm.wav"
    sf.write(str(h_wav), y_h.astype(np.float32), SR)
    notes = transcribe(h_wav, model, args)
    q, dbg = quantize(notes, beat)
    info.update(dbg)
    n_beats = (max(n[1] for n in q) / STEPS) if q else 1
    dens = len(q) / max(n_beats, 1)
    info.update(notes=len(q), notes_per_beat=round(dens, 2))
    if not q or dens < args.min_density:
        return dict(status="reject", note="almost no notes", **info)
    if dens > args.max_density:
        return dict(status="reject", note="too many notes (drums/noise leaked in)", **info)
    pitches = [n[2] for n in q]
    info.update(mean_pitch=round(float(np.mean(pitches)), 1),
                bars=round(n_beats / 4, 1))
    write_midi(q, beat["bpm"], out_mid)
    return dict(status="ok", note="", **info)


# --------------------------------------------------------------------------- main
def slug(t):
    return re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_")[:50] or "track"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", help="text file with the timestamp list")
    ap.add_argument(
        "--url", help="video URL (default: taken from the tracks file)")
    ap.add_argument(
        "--audio-dir", help="use local audio files instead (one file = one track)")
    ap.add_argument(
        "--audio-file", help="ONE long audio file you downloaded yourself; cut with the timestamps in --tracks")
    ap.add_argument("--cookies-from-browser",
                    help="firefox / edge / chrome: use that browser's YouTube login")
    ap.add_argument(
        "--cookies", help="cookies.txt file exported from your browser")
    ap.add_argument("--out", default="data/lofi/youtube")
    ap.add_argument("--prefix", default="",
                    help="added to every output file name, e.g. v2_ (keeps two videos apart)")
    ap.add_argument("--report", default="logs/youtube_to_midi_report.csv")
    ap.add_argument("--only", help="track numbers, e.g. 1-3,7")
    ap.add_argument("--list", action="store_true",
                    help="only show the parsed track list")
    ap.add_argument("--redo", action="store_true",
                    help="overwrite existing midi files")
    ap.add_argument("--keep-audio", action="store_true",
                    help="do not delete the downloaded audio")
    ap.add_argument("--trim", type=float, default=1.0,
                    help="seconds cut off both ends of each track")
    # beats
    ap.add_argument("--start-bpm", type=float, default=80)
    ap.add_argument("--min-bpm", type=float, default=55)
    ap.add_argument("--max-bpm", type=float, default=105)
    ap.add_argument("--min-inlier", type=float, default=0.80)
    ap.add_argument("--min-salience", type=float, default=1.10)
    # transcription
    ap.add_argument("--hpss-margin", type=float,
                    default=2.0, help="0 = no drum removal")
    ap.add_argument("--onset-threshold", type=float, default=0.5)
    ap.add_argument("--frame-threshold", type=float, default=0.3)
    ap.add_argument("--min-note-ms", type=float, default=100)
    ap.add_argument("--min-amp", type=float, default=0.25)
    ap.add_argument("--min-pitch", type=int, default=48,
                    help="C3; lower notes are mostly bass, dropped")
    ap.add_argument("--max-pitch", type=int, default=84, help="C6")
    ap.add_argument("--keep-overtones", action="store_true",
                    help="do not remove overtone ghost notes")
    ap.add_argument("--min-density", type=float,
                    default=0.3, help="notes per beat")
    ap.add_argument("--max-density", type=float, default=8.0)
    args = ap.parse_args()

    out = Path(args.out)
    tmp = out / "_audio_tmp"

    # ---- build the job list: (number, title, source file, start, duration)
    jobs, url, info = [], args.url, None
    if args.audio_dir:
        exts = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus"}
        files = sorted(p for p in Path(args.audio_dir).iterdir()
                       if p.suffix.lower() in exts)
        for i, f in enumerate(files, 1):
            jobs.append([i, f.stem, f, 0.0, None])
    else:
        if not args.tracks:
            sys.exit("give --tracks tracks.txt (or --audio-dir)")
        tracks, url_in_file = parse_tracks(args.tracks)
        url = url or url_in_file
        if not tracks:
            sys.exit("no 'time title' lines found in the tracks file")
        for i, (st, title) in enumerate(tracks, 1):
            jobs.append([i, title, None, float(st), None])
    want = parse_only(args.only, len(jobs))

    if args.list:
        print(f"video: {url}")
        for j in jobs:
            nxt = jobs[j[0]][3] if (
                not args.audio_dir and j[0] < len(jobs)) else None
            length = f"{(nxt - j[3]) / 60:.1f} min" if nxt else "to the end"
            print(
                f"{j[0]:3d}  {int(j[3] // 60):3d}:{int(j[3] % 60):02d}  {length:>9}  {j[1]}")
        return

    out.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if j[0] in want and (args.redo or not (
        out / f"{args.prefix}{j[0]:02d}_{slug(j[1])}.mid").exists())]
    if not todo:
        print("nothing to do (all selected tracks already exist; use --redo to overwrite)")
        return

    ffmpeg = find_ffmpeg()
    tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        full, total = None, None
        if not args.audio_dir:
            if args.audio_file:
                full = Path(args.audio_file)
                if not full.exists():
                    sys.exit(f"audio file not found: {full}")
                total = media_duration(ffmpeg, full)
                info = {"title": full.name,
                        "uploader": "(own download)", "license": "Creative Commons (stated by user)"}
            else:
                if not url:
                    sys.exit(
                        "no video URL: add --url or keep the links in the tracks file")
                full, info = download_audio(url, tmp, ffmpeg, args)
                total = float(info.get("duration") or 0)
            lic = str(info.get("license") or "")
            with open(out / "SOURCES.txt", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d')}  {url}\n  title: {info.get('title')}\n"
                        f"  uploader: {info.get('uploader')}\n  licence field: {lic or '(none reported)'}\n"
                        f"  tracks: {len(jobs)}\n"
                        + "".join(f"    {int(j[3] // 3600)}:{int(j[3] % 3600 // 60):02d}:{int(j[3] % 60):02d}  {j[1]}\n"
                                  for j in jobs) + "\n")
            if "creative commons" not in lic.lower():
                print(f"\nNOTE: YouTube did not report a Creative Commons licence for this video "
                      f"(field: '{lic or 'none'}'). You said it is CC - check the video description, "
                      f"and keep the credit in SOURCES.txt.\n")
            for j in jobs:                               # track length = until next timestamp
                j[2] = full
            for idx, j in enumerate(jobs):
                end = jobs[idx + 1][3] if idx + 1 < len(jobs) else total
                j[4] = (end - j[3]) if end else None

        model = load_bp_model()
        for num, title, src, start, dur in todo:
            name = f"{args.prefix}{num:02d}_{slug(title)}"
            t_start = time.time()
            seg = tmp / f"{name}.wav"
            a = start + args.trim
            d = (dur - 2 * args.trim) if dur else None
            cut_segment(ffmpeg, src, a, d, seg)
            try:
                r = process_track(seg, out / f"{name}.mid", model, args, tmp)
            except Exception as e:      # noqa  keep going on a bad track
                r = dict(status="error", note=f"{type(e).__name__}: {e}")
            if not args.keep_audio:
                seg.unlink(missing_ok=True)
            r.update(n=num, title=title)
            rows.append(r)
            extra = " ".join(f"{k}={r[k]}" for k in (
                "bpm", "notes", "notes_per_beat", "bars", "margin") if k in r)
            print(f"[{num:2d}/{len(jobs)}] {r['status']:6} {title[:34]:34} {extra} {r.get('note', '')} "
                  f"({time.time() - t_start:.0f}s)")
    finally:
        if rows:
            cols = ["n", "title", "status", "note", "bpm", "mult", "inlier", "salience", "margin",
                    "notes", "notes_per_beat", "bars", "mean_pitch"]
            new = not Path(args.report).exists()
            with open(args.report, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerows(rows)
        if not args.keep_audio and tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
            print("audio files deleted")
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{ok}/{len(rows)} tracks written to {out}  (report: {args.report})")
    if ok:
        print("next:  python src/events_prep.py   (then train)")


if __name__ == "__main__":
    main()
