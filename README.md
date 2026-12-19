# Anime LSTM

## What it is

An LSTM neural network that composes endless piano study music, a mix of anime-style and lofi. It writes MIDI files and runs locally on a CPU.

## How it works

1. **Training data.** Piano MIDI files in several styles: anime, lofi and classical. Some of the lofi was transcribed from audio. Every song is reduced to a single melody line and moved to one key (C major / A minor).
2. **What the network learns.** It reads a melody as a sequence of notes. Each note has a pitch, a length and its place in the bar. The network learns to predict the next note. Each song carries a style label, so the network learns the character of each style. Blending styles means mixing those labels.
3. **Chords first.** A second, small network picks a chord progression, one chord per bar. The melody is then generated to fit those chords.
4. **Structure.** The model writes a theme, then repeats and varies it (A, A', B, A). For each phrase it writes several candidates and keeps the best one. This brings the melody back and makes it memorable.
5. **Clash check.** Afterwards, any melody note that would clash with the chord is shortened or moved. The piano never plays grinding notes.
6. **Lofi finish.** A separate step adds swing, a laid-back feel and, when rendering audio, tape-style effects. It never changes the notes.

## Limits

- The dataset is small (hundreds of songs), so the model can overfit.
- Quality was judged by ear, not by accuracy numbers.
- The training data and trained models are private and not included in this repository.

## Quick start

```powershell
python src/event_generator.py --style lofi --minutes 3 --out outputs\piece.mid
python src/lofi_style.py outputs\piece.mid --wav outputs\piece.wav
```

## Status

Work in progress.

## License

License: to be decided.
