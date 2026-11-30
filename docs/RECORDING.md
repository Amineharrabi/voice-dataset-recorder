# Recording a voice dataset: how-to

Commands below are run from the repo folder with the venv's Python (`.venv\Scripts\python` on Windows,
`.venv/bin/python` elsewhere). Plain `python` works too if it has the requirements installed.

## How much to record

Fine-tuning a pre-trained TTS model on a new voice can work with well under an hour, but more data gives more
natural rhythm. A good target is **1.5–2 hours of clean speech**. Recording takes about 2.5× the final speech time
(pauses, retakes), so plan for 4–5 hours at the mic in sessions of at most 45 minutes. The included lists are
~80 minutes of speech; your own texts add the rest.

| Set | Lines | Purpose |
|---|---|---|
| CMU ARCTIC prompts (`reading/source/`) | 1,132 | designed for phonetic coverage (old-novel style) |
| `reading/coverage_original.txt` | ~200 | everyday speech, technical words, questions, exclamations, rare sounds |
| `reading/hard_cases.txt` | ~100 | numbers, money, dates, acronyms, names, prosody, with exact `say:` forms |
| `reading/my_texts/*.txt` | yours | your own paragraphs: the most valuable lines (see `example.txt`) |

The sets are interleaved evenly, so every session gets a similar mix.

## Before the first session

1. **Write your own texts** in `reading/my_texts/` (any `.txt` not starting with "example").
2. **Pick the mic**: `prompter.py --list-devices`. Record the physical mic, not a virtual "AI noise removal" device:
   the model would learn its artefacts. Pin it with `"device"` in `local_settings.json` (copy the example file).
3. **Choose where recordings go**: `"out"` in `local_settings.json`. Keeping them outside the repo is safest
   (`git clean -x` would delete ignored files). Back this folder up after every session.
4. **Placement**: mark the mic and chair position with tape and take a photo, so every session matches. 15–20 cm
   from your mouth, slightly off to the side to avoid pops.
5. **Room**: fans/AC off, windows closed, phone on silent, voice chat/OBS/games closed. Soft furnishings help.
6. **Rehearsal**: `prompter.py --rehearse`, read ~20 lines, Esc → Y, then `cut_session.py voice\rehearsal\<folder>`
   and open its `cut\review.html`. Rehearsals never count as progress.

## The mic check (first screen)

- The top line shows the device and the mode. On Windows it should say `exclusive (raw signal)`. `SHARED` in amber
  means another app holds the mic, and Windows audio effects (possibly a noise gate) apply: close that app and
  restart.
- Say a sentence at reading volume. Peaks (white tick) should land in the **green zone, −24 to −6 dBFS**.
- "room noise" is the quietest 300 ms of the last 20 s, measured above 90 Hz (mains hum at 50/60 Hz doesn't count;
  it's filtered out later). "peak above noise" should be **35 dB or more**; below that, an amber hint appears.
  Move closer or quiet the room: more gain raises the noise as much as the voice.
- Red warnings: **digital silence** (mute switch, gain at zero, wrong device, or a gate in shared mode) and
  **clipping** (too loud: sit back or lower the gain). With nothing but digital silence, Enter refuses to start.
- The last 20 s heard before Enter (or Esc) is saved to `<out>/mic_checks/`, so the check can be listened to.

## Every session

1. Check the mic/chair position against the photo. Water nearby.
2. `prompter.py` (full screen). It continues from the first line not done yet.
3. Mic check, then Enter: recording starts (● REC at the top), then **stay silent for 10 s** (room tone, used to
   measure the noise floor).
4. Read. Keys:

   | Key | Does |
   |---|---|
   | Space / → / ↓ / PageDown | line done, next line |
   | R | redo: that attempt was bad, read the same line again |
   | ← / ↑ / PageUp / Backspace | back one line (the newest take wins) |
   | S | skip this line for good |
   | P | pause / resume (talk, cough, drink freely while paused) |
   | Esc, then Y | end the session and save the recording |

   A presenter clicker works too (it sends PageDown/PageUp) and is quieter than a keyboard.
5. Glance at the slim meter under ● REC now and then: red warnings appear under it if the mic goes silent or
   clips.
6. Stop around 40–45 minutes (the timer turns amber at 40 and red at 45). Esc → Y.
7. Back up the output folder. Then run the cutter (below).

If the PC crashes mid-session, the recording up to that moment is still a valid WAV and the log is complete up to
the last key press.

## How to read

- **Read the line silently first, then say it.** That pause gives a clean gap between clips.
- Press the key **after you've stopped talking**, gently, and wait a beat before the next line. If you stumble,
  stop, then press R: a key pressed mid-word leaves the end of that word at the start of the next take. The cutter
  drops such leftovers when a pause follows them, and flags the take when it can't.
- Your normal voice, pace and energy: not an audiobook voice, not a performance. Read the old-novel ARCTIC lines as
  if they were your own script.
- Keep the energy the same across sessions; the same time of day helps. Don't record with a cold or a tired voice.
- Sip water often: a dry mouth makes lip smacks and clicks before words, and the model learns those too.
- Amber `say:` lines show how to read numbers and symbols ("$24" → "twenty-four dollars"). Read the `say:` version:
  it becomes the transcript. Amber `note:` lines are pronunciation or stress hints.
- The next line is previewed small and half-bright right under the current one: glance at it while you finish
  the current line, so you're ready, but finish speaking before you press the key.
- Paragraphs from your own texts also show the previous sentence dimmed above: let the sentences flow like real
  narration, pressing Space at the end of each sentence.

## After every session: cut and check

```
cut_session.py <out>\sessions\session_01
```

It reads `log.csv` and `raw\recording.wav` (never modifies them) and writes everything into the session's `cut\`
folder: about a minute for the cutting, plus ~1.7 s per clip for the Whisper check on a CPU (around 10 minutes for
a 45-minute session). `--no-whisper` skips the check. The first run downloads the Whisper model (`small.en`,
~480 MB) unless it's already cached.

What it does:
1. Places every key press in the recording from its logged audio position (for `--external-recorder` sessions it
   finds the sync chirps instead, or matches the speech itself if those are missing).
2. Measures the noise floor from the room tone, and warns if that's pure digital silence (something gates the mic).
3. Keeps the newest take of every line that ended with Space; takes ended by R, ← or P are dropped.
4. Finds where the speech starts and ends inside each take and cuts it with 0.15 s before and 0.2 s after,
   starting after the release click of the key that showed the line and stopping short of the next key press.
   Clips are mono, 24-bit, at the recording's sample rate.
5. Measures every clip and runs Whisper on it to compare with the expected text.

Open `cut\review.html`: the summary, the room tone to listen to, every flagged clip with a player, the unflagged
clips where Whisper heard a word or two differently, and a random sample of the rest. Listen to every flagged clip,
and give the small differences a quick listen: most are Whisper's spelling of a name, but a one-word slip ("straight
after" read for "right after") stays under the flag threshold in a long line and would leave a wrong word in the
transcript.

| Flag | Meaning | What to do |
|---|---|---|
| `text_mismatch` | Whisper heard something quite different (word error rate > 50%) | listen; probably re-record |
| `text_check` | small difference (> 15%): often Whisper's own quirk (a dropped "hmm", a name, a number format) | listen |
| `clipping` / `hot_peak` | the peak hit 0 dBFS / is above −1 dBFS | lower the gain next session |
| `quiet` / `low_snr` | speech below −38 dBFS / less than 30 dB above the noise | mic closer, quieter room |
| `starts_at_window_edge` / `ends_at_window_edge` | speech touches the start/end of the take: may be cut off | listen; stop talking before pressing the key |
| `very_short` / `very_long` | under 0.4 s / over 20 s of speech | listen |
| `from_paused_take` | the kept take had no speech, so the take before the pause was used | listen |
| `no_speech` | nothing found for a line marked done | re-record it |

Other files in `cut\`: `report.csv` (timing, levels, SNR, Whisper text and flags per clip), `summary.txt`,
`summary.json`, `roomtone.wav`, `clips\<line id>.wav`.

The summary's "min of speech per minute at the mic" is the real number behind the session estimates: if it's
well below 0.4, the reading will take longer than planned.

To re-record a line: `prompter.py --start <line id>`, read it, press Space, then Esc → Y. The newest take wins when
the dataset is exported.

## Export the dataset

```
export_dataset.py --sr 22050 --allow text_check
```

Takes the newest clip of every line across all cut sessions, leaves out flagged clips (unless the flag is listed
in `--allow`), converts to mono 16-bit at `--sr` (default 24 kHz) with an 80 Hz high-pass (`--highpass 0` turns it
off), and writes `dataset/wavs/`, `dataset/metadata.csv` (`id|transcript|transcript`, the LJSpeech layout most TTS
fine-tuning scripts accept), `manifest.csv` and `excluded.csv`. `--holdout session_03` exports that session to
`dataset/holdout/` instead, for evaluation (e.g. voice similarity on audio the model never saw).

Transcripts are the `say:` form when there is one, else the text as written. Depending on your TTS recipe you may
still want to normalise the rest (e.g. spell out acronyms like "GPU" → "G P U").

## Editing the texts once recording has started

Progress is tracked by line ID, and IDs come from positions in the files. So after the first session:
- fixing a typo in place is fine,
- **add** new lines or paragraphs only at the **end** of a file,
- don't delete or insert lines in the middle (that renumbers everything after them).

The prompter rebuilds the reading order automatically. The log also stores the exact text shown for every line,
so clips can always be matched to what was read.

## What the prompter writes

- `<out>/progress.json`: which lines are done or skipped (and in which session).
- `<out>/sessions/session_NN/raw/recording.wav`: the recording (the original: never edit it).
- `<out>/sessions/session_NN/log.csv`: every event, with `t` (seconds since the session started) and `audio_s`
  (position in `recording.wav`): `show`, `next`, `redo`, `back`, `skip`, `pause`, `resume`, room tone start/end.
- `<out>/sessions/session_NN/session.json`: device, capture mode, sample rate, start/end time, lines read, redos,
  skips, recorded seconds, dropouts.
- `<out>/sessions/session_NN/reading_order_snapshot.tsv`: the exact reading order used in that session.
- `<out>/mic_checks/<session>.wav`: the last 20 s of the mic check before the session started.

Options: `--device "<part of a name>"`, `--out <folder>`, `--start <line id>`, `--rehearse`, `--shared` (force
WASAPI shared mode), `--external-recorder` (record nothing, play sync chirps for a separate recorder; Windows only).

## Troubleshooting

- **"The mic is sending pure digital silence"**: check the mic's mute switch and gain. In `SHARED` mode it's often a
  Windows audio effect gating the signal: close other apps using the mic so exclusive mode works, or turn off the
  device's audio enhancements in Windows sound settings.
- **High "room noise" but the room is quiet**: often mains hum. The meter already ignores everything under 90 Hz;
  if it's still high, try another USB port (rear, no hub) and keep the mic cable away from power cables.
- **"sounddevice is missing"**: you're running a Python without the requirements; use the venv's Python.
- **Whisper is slow**: it runs on the CPU (~1.7 s per clip, because every clip is padded to Whisper's 30 s
  window). `--device cuda` works if CTranslate2's CUDA libraries are installed; `--no-whisper` skips the check.
