# Voice Dataset Recorder

Record your own voice dataset for fine-tuning a text-to-speech model: a full-screen reading prompter that records
your mic and shows a live mic check, a cutter that turns each session into clean, checked one-line clips, and an
exporter that assembles everything into an LJSpeech-style dataset (`wavs/` + `metadata.csv`).

| Mic check before every session | Reading (recording) |
|---|---|
| ![Mic check](docs/img/mic_check.png) | ![Reading](docs/img/reading.png) |

## What it does

- **Prompter** (`prompter.py`): one line at a time, full screen, black background, with the next line previewed
  small and dimmed right under it so you can read ahead. Keys for next, redo, back, skip and pause. Progress carries over
  between sessions automatically.
- **Recording built in**: 48 kHz, 24-bit mono WAV per session. Every key press is stamped with its exact position
  in the recording (from the audio clock), so lines can be cut without any manual syncing. The WAV header is
  updated every second, so a crash still leaves a valid file.
- **Live mic check**: level meter, peak hold, room noise and speech-above-noise (measured above 90 Hz, so mains
  hum doesn't count), with warnings for digital silence, clipping and dropouts. It won't start recording while the
  mic sends only silence.
- **Raw signal on Windows**: records in WASAPI exclusive mode, bypassing Windows audio effects. Some noise
  suppression effects gate quiet audio to digital silence, which clips the soft starts and ends of words: bad
  training data that's easy to miss by ear. If another app holds the mic, it falls back to shared mode and says so.
- **Cutter** (`cut_session.py`): keeps the newest good take of every line, cuts at the speech boundaries with
  padding, measures level, peak, clipping and SNR, and checks every clip against its text with Whisper
  (faster-whisper). Writes a `review.html` with a player for every flagged clip.
- **Exporter** (`export_dataset.py`): newest clip per line across all sessions, flagged clips left out (or allowed
  per flag), resampled and high-passed, as `wavs/` + `metadata.csv` (+ an optional hold-out session for evaluation).
- **Reading lists included** (~1,450 lines, roughly 80 minutes of speech): the CMU ARCTIC prompts (phonetic
  coverage), ~200 modern everyday/technical sentences, ~100 hard cases (numbers, money, dates, acronyms, names,
  prosody) with exact "say:" forms, plus your own texts in `reading/my_texts/`.

## Quick start (Windows)

You need Python 3.10+ and [ffmpeg](https://ffmpeg.org/) on your PATH (the cutter and exporter use it).

```
git clone https://github.com/Amineharrabi/voice-dataset-recorder
cd voice-dataset-recorder
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python prompter.py --list-devices      # find your mic
.venv\Scripts\python prompter.py --rehearse --device "USB"   # 5-minute practice run, progress not saved
.venv\Scripts\python cut_session.py voice\rehearsal\<folder>  # cut + check, then open cut\review.html
```

Then the real sessions (about 45 minutes each, ~5–6 for all the included lines):

```
.venv\Scripts\python prompter.py
.venv\Scripts\python cut_session.py voice\sessions\session_01
...
.venv\Scripts\python export_dataset.py --sr 22050 --allow text_check
```

To avoid typing `--device` every time, and to keep the recordings outside the repo, copy
`local_settings.example.json` to `local_settings.json` and set `device` (part of the mic's name) and `out` (where
the sessions go). The prompter builds `reading/reading_order.tsv` itself whenever a text changes.

## Add your own texts

The included lists give coverage; your own texts give the model **your** delivery. Put paragraphs written the way
you actually talk (your videos, podcast, streams) in `reading/my_texts/*.txt`, following `example.txt`: one
sentence per line, paragraphs separated by a blank line, each starting with a `## title`. The folder is git-ignored
except for the example. The prompter shows the previous and next lines of a paragraph dimmed, so it reads like
real narration.

## Recording tips (short version)

- Read each line silently first, then say it. Press the key **after** you've stopped talking.
- Normal speaking voice and pace, not an audiobook voice. Same energy, mic position and room every session.
- Mic 15–20 cm away. Closer beats more gain: gain raises the room noise too. Aim for speech peaks between −24 and
  −6 dBFS and at least 35 dB above the room noise (the mic check shows both).
- Close voice chat, OBS and games before a session: they can keep the mic from opening in exclusive mode.

The full how-to, including what every cutter flag means, is in [docs/RECORDING.md](docs/RECORDING.md).

## Output

```
voice/                                  (or "out" from local_settings.json)
  progress.json
  sessions/session_01/
    raw/recording.wav                   the original recording, never modified
    log.csv                             every key press with its time and position in the recording
    session.json                        device, mode, sample rate, lines read, dropouts...
    cut/clips/<line id>.wav             one clip per line (48 kHz, 24-bit)
    cut/report.csv, review.html         levels, SNR, Whisper text, word error rate, flags
dataset/                                from export_dataset.py
  wavs/<line id>.wav
  metadata.csv                          <line id>|<transcript>|<transcript>
  manifest.csv, excluded.csv
```

## Status

Tested on Windows 11 with a USB microphone (WASAPI exclusive mode), with a loopback test through the VB-Audio
Virtual Cable (logged positions consistent to ~15 ms, no dropouts), and with synthetic sessions (redo, back, skip,
pause, clock drift; every clip correct). macOS and Linux should work through PortAudio without exclusive mode, but
are untested. The `--external-recorder` mode (separate recorder synced by chirps) is Windows-only.

## Credits and licences

- Code: MIT (see [LICENSE](LICENSE)).
- CMU ARCTIC prompts: Kominek & Black, Carnegie Mellon University, redistributed unmodified under their licence
  ([reading/source/LICENSE-CMU-ARCTIC.txt](reading/source/LICENSE-CMU-ARCTIC.txt)).
- Built on [sounddevice](https://github.com/spatialaudio/python-sounddevice),
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper), NumPy, SciPy and ffmpeg.
