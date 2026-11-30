"""Cut a recorded reading session into one clip per line, and check every clip.

Input: a session folder written by prompter.py (log.csv + session.json + raw/recording.wav). With
--external-recorder sessions, copy the recorder's file into raw/ (or pass --audio). The audio is only read, never
modified. Needs ffmpeg on the PATH (decoding) and, for the text check, faster-whisper.

Steps:
  1. Decode the recording (ffmpeg) and pick the channel with the voice (or a mix if both carry it).
  2. Map log time to audio time: from the audio positions the prompter logged (its own recordings), or, for an
     external recorder, by finding the start and end sync chirps (matched filter, including clock drift).
     Fallbacks: only one chirp found -> no drift correction; none found -> align the log's reading windows with the
     speech activity in the audio (works with the clap fallback too).
  3. Measure the noise floor from the room tone (above 90 Hz, so mains hum doesn't count).
  4. Turn the log into takes: for every line, the newest take ended with "next" is kept; takes ended by redo,
     back or pause are dropped (a take ended by pause is only used if the kept take after it has no speech).
  5. Inside each kept take's window, find where speech starts and ends, pad it, and write the clip.
  6. Measure each clip (peak, clipping, level, SNR, edges) and, if faster-whisper is available, transcribe it and
     compare with the expected text (word error rate).
  7. Write cut/report.csv, cut/summary.json, cut/summary.txt, cut/review.html (listen to flagged clips) and
     cut/roomtone.wav.

Usage:
  python cut_session.py voice/sessions/session_01
  python cut_session.py voice/sessions/session_02 --no-whisper
  python cut_session.py voice/sessions/session_03 --audio path/to/external_recorder_file.wav
"""
import argparse
import csv
import html
import json
import os
import random
import re
import subprocess
import sys
import time
import wave

import numpy as np
from scipy import signal

ANALYSIS_SR = 16000
HOP = 0.010                     # energy frame, seconds
AUDIO_EXT = (".wav", ".flac", ".mp3", ".m4a", ".aif", ".aiff", ".bwf", ".ogg", ".opus")
WINDOW_ENDERS = {"next", "redo", "back", "skip", "pause", "session_end_requested", "window_closed"}

# padding and guards (seconds)
PAD_BEFORE, PAD_AFTER = 0.15, 0.20
SEARCH_BEFORE, SEARCH_AFTER = 0.15, 0.10   # how far outside the logged window speech may be found
KEY_GUARD = 0.08                          # stay this far before the logged key press (key click)
RELEASE_GUARD = 0.20                      # and start this long after the press that showed the line: the key's
                                          # release click comes 0.08-0.18 s after the press
ONSET_MIN = 0.06                          # speech must stay above threshold this long (rejects key clicks)

# flag thresholds
LOW_SNR_DB, LOW_LEVEL_DB, HOT_PEAK_DB = 30.0, -38.0, -1.0
WER_CHECK, WER_BAD = 0.15, 0.5


# ---------------------------------------------------------------- audio io
def ffprobe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=sample_rate,channels,codec_name,bits_per_raw_sample,bits_per_sample,sample_fmt"
                          ":format=duration", "-of", "json", path], capture_output=True, text=True, check=True)
    j = json.loads(out.stdout)
    s = j["streams"][0]
    bits = int(s.get("bits_per_raw_sample") or s.get("bits_per_sample") or 0) or None
    return {"sr": int(s["sample_rate"]), "channels": int(s["channels"]), "codec": s["codec_name"],
            "bits": bits, "sample_fmt": s.get("sample_fmt"), "duration": float(j["format"]["duration"])}


def decode(path, sr=None, pan=None):
    """Decode to float32. pan=None keeps all channels -> (n, ch); pan='c0' / 'mix' -> mono (n,)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path]
    af = []
    if pan == "mix":
        af.append("pan=mono|c0=0.5*c0+0.5*c1")
    elif pan is not None:
        af.append(f"pan=mono|c0={pan}")
    if af:
        cmd += ["-af", ",".join(af)]
    if sr:
        cmd += ["-ar", str(sr)]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype="<f4")
    return x


def write_wav24(path, x, sr):
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    i = np.round(x * 8388607.0).astype("<i4")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(sr)
        w.writeframes(i.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


def db(x, floor=-120.0):
    return np.maximum(20 * np.log10(np.maximum(np.abs(x), 1e-12)), floor)


# ---------------------------------------------------------------- session files
def load_log(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["t"] = float(r["t"])
    return rows


def find_audio(session_dir, explicit):
    if explicit:
        return explicit
    cands = []
    for d in (os.path.join(session_dir, "raw"), session_dir):
        if os.path.isdir(d):
            cands += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(AUDIO_EXT)]
        if cands:
            break
    if not cands:
        sys.exit(f"No recorder file found in {session_dir}\\raw\\ (copy it there, or pass --audio).")
    if len(cands) > 1:
        sys.exit("Several audio files found; pass the right one with --audio:\n  " + "\n  ".join(cands))
    return cands[0]


# ---------------------------------------------------------------- sync
def chirp_template(spec, sr):
    n = int(sr * spec["sweep_s"])
    t = np.arange(n) / sr
    k = (spec["f1"] - spec["f0"]) / spec["sweep_s"]
    fade = max(1, int(0.01 * sr))
    env = np.minimum(1.0, np.minimum(np.arange(n) / fade, (n - 1 - np.arange(n)) / fade))
    sweep = env * np.sin(2 * np.pi * (spec["f0"] * t + 0.5 * k * t * t))
    gap = np.zeros(int(sr * spec["gap_s"]))
    parts = []
    for c in range(spec["count"]):
        parts.append(sweep)
        if c < spec["count"] - 1:
            parts.append(gap)
    return np.concatenate(parts).astype(np.float32)


def find_chirp(x, tmpl, sr, t0, t1):
    """Normalised matched filter in x[t0:t1]. Returns (time of chirp start, score, prominence) or None."""
    a, b = max(0, int(t0 * sr)), min(len(x), int(t1 * sr))
    seg = x[a:b].astype(np.float64)
    if len(seg) < len(tmpl) * 2:
        return None
    corr = signal.oaconvolve(seg, tmpl[::-1].astype(np.float64), mode="valid")
    c2 = np.concatenate([[0.0], np.cumsum(seg * seg)])
    energy = np.sqrt(np.maximum(c2[len(tmpl):] - c2[:-len(tmpl)], 1e-20)) * np.linalg.norm(tmpl)
    ncc = corr / energy
    i = int(np.argmax(ncc))
    score = float(ncc[i])
    excl = int(1.5 * sr)
    rest = np.concatenate([ncc[:max(0, i - excl)], ncc[i + excl:]])
    ref = float(np.percentile(np.abs(rest), 99.9)) if len(rest) > 100 else 1e-3
    return (a + i) / sr, score, score / max(ref, 1e-3)


def chirp_ok(res):
    return res is not None and res[1] > 0.25 and res[2] > 3.0


def frame_energy_db(x, sr):
    sos = signal.butter(4, 90, "hp", fs=sr, output="sos")   # 90 Hz: removes the 50 Hz mains hum
    y = signal.sosfilt(sos, x.astype(np.float64))
    hop = int(HOP * sr)
    n = len(y) // hop
    fr = y[:n * hop].reshape(n, hop)
    e = np.mean(fr * fr, axis=1)
    e = np.convolve(e, [0.5, 0.5], mode="same")      # ~20 ms smoothing
    return 10 * np.log10(np.maximum(e, 1e-14))


def reading_windows(log):
    """Every 'show' with the event that ended it."""
    wins = []
    cur = None
    for r in log:
        ev = r["event"]
        if ev == "show":
            if cur is not None:   # shouldn't happen (show without ender), close it anyway
                cur["end_event"], cur["t_end"] = "show", r["t"]
                wins.append(cur)
            cur = {"idx": int(r["idx"]), "item_id": r["item_id"], "take": int(r["take"]), "text": r["detail"],
                   "t_show": r["t"]}
        elif ev in WINDOW_ENDERS and cur is not None:
            cur["end_event"], cur["t_end"] = ev, r["t"]
            wins.append(cur)
            cur = None
    return wins


def envelope_align(e_db, thr, wins, audio_dur):
    """Fallback sync: slide the log's expected-speech mask over the detected speech mask."""
    fps = int(round(1 / HOP))
    det = (e_db > thr).astype(np.float64)
    span = max(w["t_end"] for w in wins) + 1.0
    pred = np.zeros(int(span * fps) + 1)
    for w in wins:
        if w["t_end"] - w["t_show"] > 1.5:
            pred[int((w["t_show"] + 0.6) * fps):int((w["t_end"] - 0.4) * fps)] = 1.0
    if len(pred) >= len(det):
        return None
    c = signal.fftconvolve(det - det.mean(), (pred - pred.mean())[::-1], mode="valid")
    i = int(np.argmax(c))
    excl = 2 * fps
    rest = np.concatenate([c[:max(0, i - excl)], c[i + excl:]])
    prom = float(c[i] / max(np.max(rest), 1e-9)) if len(rest) else 99.0
    return i / fps, prom


# ---------------------------------------------------------------- speech bounds
def speech_bounds(e_db, thr, t0, t1, leftover_zone=0.12, leftover_gap=0.30):
    """First/last speech in [t0, t1] (seconds) with a sustained-onset rule and 6 dB hysteresis.

    Speech that already runs at the very start of the window and is followed by a pause is a leftover of the
    previous attempt (R or Space pressed while still talking): it is skipped."""
    fps = 1 / HOP
    a, b = max(0, int(t0 * fps)), min(len(e_db), int(t1 * fps))
    if b - a < 3:
        return None
    seg = e_db[a:b]
    above = seg > thr
    k = max(1, int(round(ONSET_MIN * fps)))
    run = np.convolve(above.astype(int), np.ones(k, dtype=int), mode="valid") == k
    idx = np.flatnonzero(run)
    if len(idx) == 0:
        return None
    on, off = idx[0], idx[-1] + k - 1
    gap = int(leftover_gap * fps)
    while on <= leftover_zone * fps:
        quiet = ~above[on:]
        # first stretch of `gap` quiet frames after the onset
        qrun = np.convolve(quiet.astype(int), np.ones(gap, dtype=int), mode="valid") == gap
        qidx = np.flatnonzero(qrun)
        if len(qidx) == 0:
            break
        after = idx[idx > on + qidx[0] + gap - 1]
        if len(after) == 0:
            break
        on = after[0]
    soft = seg > thr - 6
    cap = int(0.15 * fps)                 # soft starts/ends: extend at most 150 ms
    on_min, off_max = max(0, on - cap), min(len(seg) - 1, off + cap)
    while on > on_min and soft[on - 1]:
        on -= 1
    while off < off_max and soft[off + 1]:
        off += 1
    return (a + on) * HOP, (a + off + 1) * HOP


# ---------------------------------------------------------------- text check
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
UNITS = {"gb": "gigabytes", "mb": "megabytes", "kb": "kilobytes", "tb": "terabytes", "khz": "kilohertz",
         "hz": "hertz", "km": "kilometers", "kg": "kilograms", "ms": "milliseconds", "fps": "frames per second"}
FILLERS = {"hm": "hmm", "mm": "hmm", "um": "hmm", "umm": "hmm", "uh": "hmm", "er": "hmm", "ah": "hmm"}


def int_words(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + int_words(n % 100))
    for div, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= div:
            return int_words(n // div) + " " + name + ("" if n % div == 0 else " " + int_words(n % div))
    return str(n)


ORDINAL_END = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
               "nine": "ninth", "twelve": "twelfth"}


def ordinal_words(n):
    *head, last = int_words(n).split()
    last = ORDINAL_END.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join(head + [last])


def spell_numbers(s):
    """Whisper writes '40 GB', '$24', '12%', '20th'; the transcripts say 'forty gigabytes'. Spell those out."""
    s = re.sub(r"\b(\d{1,9})(?:st|nd|rd|th)\b", lambda m: " " + ordinal_words(int(m.group(1))) + " ", s, flags=re.I)

    def num(m):
        whole, frac = m.group(1).replace(",", ""), m.group(2)
        out = int_words(int(whole)) if len(whole) < 13 else whole
        if frac:
            out += " point " + " ".join(ONES[int(d)] for d in frac)
        return " " + out + " "
    s = re.sub(r"\$\s?(\d[\d,]*(?:\.\d+)?)", r"\1 dollars", s)
    s = re.sub(r"(\d[\d,]*)(?:\.(\d+))?", num, s)
    s = re.sub(r"\b(" + "|".join(UNITS) + r")\b", lambda m: UNITS[m.group(1).lower()], s, flags=re.I)
    return " ".join(s.split())


def norm_words(s):
    s = s.lower().replace("%", " percent ").replace("&", " and ").replace("-", " ").replace("—", " ")
    s = s.replace("–", " ").replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    words = [w.strip("'") for w in s.split() if w.strip("'")]
    return [FILLERS.get(w, w) for w in words]


def text_error(heard, refs):
    """Lowest WER over (heard as written, heard with numbers spelled out) x (transcript, shown text)."""
    hyps = {heard, spell_numbers(heard)}
    return min(wer(h, r) for h in hyps for r in refs if r)


def wer(hyp, ref):
    h, r = norm_words(hyp), norm_words(ref)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def load_whisper(model_name, device):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None, "faster-whisper not installed (pip install -r requirements.txt)"
    ct = "int8" if device == "cpu" else "float16"
    # device="cuda" needs the CUDA 12 cuBLAS/cuDNN libraries that CTranslate2 expects; the CPU is fast enough here.
    kw = dict(device=device, compute_type=ct, cpu_threads=os.cpu_count() if device == "cpu" else 0)
    try:
        return WhisperModel(model_name, local_files_only=True, **kw), None     # cached model, no network
    except Exception:
        pass
    try:
        print(f"  downloading Whisper model {model_name!r} (first run only)...", flush=True)
        return WhisperModel(model_name, **kw), None
    except Exception as ex:
        return None, f"could not load Whisper model {model_name!r}: {ex}"


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir")
    ap.add_argument("--audio", help="recorder file (default: the one file in <session>/raw/)")
    ap.add_argument("--channel", default="auto", help="auto | mix | 0 | 1 ...")
    ap.add_argument("--no-whisper", action="store_true")
    ap.add_argument("--whisper-model", default="small.en")
    ap.add_argument("--device", default="cpu", help="Whisper device: cpu | cuda")
    ap.add_argument("--review-sample", type=int, default=15, help="unflagged clips to add to review.html")
    args = ap.parse_args(argv)
    T0 = time.time()

    sdir = os.path.abspath(args.session_dir)
    meta = json.load(open(os.path.join(sdir, "session.json"), encoding="utf-8"))
    log = load_log(os.path.join(sdir, "log.csv"))
    audio_path = os.path.abspath(find_audio(sdir, args.audio))
    out = os.path.join(sdir, "cut")
    clip_dir = os.path.join(out, "clips")
    os.makedirs(clip_dir, exist_ok=True)
    for f in os.listdir(clip_dir):           # our own output from a previous run
        if f.endswith(".wav"):
            os.remove(os.path.join(clip_dir, f))
    notes = []

    def note(msg):
        notes.append(msg)
        print("  " + msg)

    # 1. audio
    info = ffprobe(audio_path)
    print(f"Audio: {audio_path}\n  {info['codec']} {info['sr']} Hz, {info['channels']} ch, "
          f"{info['bits'] or '?'} bit, {info['duration'] / 60:.1f} min")
    multi = decode(audio_path, ANALYSIS_SR).reshape(-1, info["channels"])
    if info["channels"] == 1 or args.channel == "0":
        chan = "c0"
    elif args.channel == "mix":
        chan = "mix"
    elif args.channel.isdigit():
        chan = f"c{int(args.channel)}"
    else:
        rms = np.sqrt(np.mean(multi[:, :2].astype(np.float64) ** 2, axis=0))
        corr = float(np.corrcoef(multi[:, 0], multi[:, 1])[0, 1]) if rms.min() > 1e-6 else 0.0
        if corr > 0.95 and abs(20 * np.log10(rms[0] / rms[1])) < 1.0:
            chan = "mix"
        else:
            chan = f"c{int(np.argmax(rms))}"
        note(f"channels: rms {db(rms[0]):.1f} / {db(rms[1]):.1f} dBFS, correlation {corr:.2f} -> using {chan}")
    if chan == "mix":
        x16 = multi[:, :2].mean(axis=1)
    else:
        x16 = multi[:, int(chan[1:])].copy()
    del multi
    dur = len(x16) / ANALYSIS_SR

    # 2. sync
    ev = {r["event"]: r["t"] for r in log}
    L_start = ev.get("chirp_start")
    L_end = ev.get("chirp_end")
    sync = {"method": None}
    start = end = None
    clock = [(r["t"], float(r["audio_s"])) for r in log if r.get("audio_s")]
    if len(clock) >= 2:
        # recorded by the prompter: every event carries its position in the file (audio clock)
        tt, ss = np.array([p[0] for p in clock]), np.array([p[1] for p in clock])
        b_fit, a_fit = np.polyfit(tt, ss, 1)
        resid = ss - (a_fit + b_fit * tt)
        sync.update(method="audio clock (recorded by the prompter)", drift_ppm=(b_fit - 1) * 1e6,
                    max_residual_ms=round(float(np.max(np.abs(resid))) * 1000, 1))
        if sync["max_residual_ms"] > 50:
            note(f"audio clock positions jitter by up to {sync['max_residual_ms']:.0f} ms (expected < 50 ms)")
        L_start = L_end = None          # don't look for chirps
    spec = meta.get("chirp")
    tmpl = chirp_template(spec, ANALYSIS_SR) if spec else None
    if L_start is not None and tmpl is not None:
        D = (L_end - L_start) if L_end is not None else 0.0
        start = find_chirp(x16, tmpl, ANALYSIS_SR, 0, max(30.0, dur - D + 10.0))
        if not chirp_ok(start):
            note(f"start chirp not found (best score {start[1]:.2f}, prominence {start[2]:.1f})" if start
                 else "start chirp not found")
            start = None
    if L_end is not None and tmpl is not None:
        if start is not None:
            guess = start[0] + (L_end - L_start)
            end = find_chirp(x16, tmpl, ANALYSIS_SR, guess - 3.0, guess + 3.0 + len(tmpl) / ANALYSIS_SR)
        else:
            end = find_chirp(x16, tmpl, ANALYSIS_SR, max(0.0, dur - 900.0), dur)
        if not chirp_ok(end):
            note(f"end chirp not found (best score {end[1]:.2f}, prominence {end[2]:.1f})" if end
                 else "end chirp not found")
            end = None

    if clock and len(clock) >= 2:
        b, a = b_fit, a_fit
    elif start and end:
        b = (end[0] - start[0]) / (L_end - L_start)
        a = start[0] - b * L_start
        sync.update(method="two chirps", drift_ppm=(b - 1) * 1e6)
        if abs(b - 1) > 500e-6:
            note(f"clock drift {(b - 1) * 1e6:.0f} ppm looks wrong; ignoring drift")
            b, a = 1.0, start[0] - L_start
            sync["method"] = "start chirp (drift rejected)"
    elif start:
        b, a = 1.0, start[0] - L_start
        sync["method"] = "start chirp only (no drift correction)"
    elif end:
        b, a = 1.0, end[0] - L_end
        sync["method"] = "end chirp only (no drift correction)"
    else:
        b, a = 1.0, None
    sync.update(start_chirp=start, end_chirp=end)

    e_db = frame_energy_db(x16, ANALYSIS_SR)
    wins = reading_windows(log)
    if not wins:
        sys.exit("The log has no reading windows (no 'show' events).")

    def to_audio(t):
        return a + b * t

    # 3. noise floor (needs the mapping; the envelope fallback needs a rough threshold first)
    if a is None:
        rough_thr = np.percentile(e_db, 10) + 12
        res = envelope_align(e_db, rough_thr, wins, dur)
        if res is None:
            sys.exit("Could not sync: no chirp found and the recording is shorter than the log.")
        a, prom = res
        sync.update(method="speech envelope (no chirp)", envelope_prominence=prom)
        note(f"synced on speech activity instead of chirps (prominence {prom:.2f}; > 1.3 is convincing)")
    sync.update(a=a, b=b)
    print(f"Sync: {sync['method']}" + (f", drift {sync['drift_ppm']:+.1f} ppm" if "drift_ppm" in sync else ""))

    rt0, rt1 = ev.get("roomtone_start"), ev.get("roomtone_end")
    if rt0 is not None and rt1 is not None and rt1 - rt0 > 2:
        n0, n1 = int((to_audio(rt0) + 1.0) / HOP), int((to_audio(rt1) - 0.3) / HOP)
        noise_frames = e_db[max(0, n0):max(0, n1)]
        noise_src = "room tone"
        write_wav24(os.path.join(out, "roomtone.wav"),
                    x16[int((to_audio(rt0) + 1.0) * ANALYSIS_SR):int((to_audio(rt1) - 0.3) * ANALYSIS_SR)],
                    ANALYSIS_SR)
    else:
        noise_frames = np.array([])
    if len(noise_frames) < 50:
        noise_frames = e_db[e_db < np.percentile(e_db, 10)]
        noise_src = "quietest 10% of the file (no usable room tone)"
    noise_med = float(np.median(noise_frames))
    noise_p95 = float(np.percentile(noise_frames, 95))
    if noise_med < -95:
        note(f"the room tone is digital silence ({noise_med:.0f} dBFS): something gates the mic (mic DSP, Windows "
             f"enhancements, NVIDIA Broadcast...). Soft word starts/ends may be cut: listen to some clips")
    thr = max(noise_med + 12.0, noise_p95 + 6.0)
    print(f"Noise floor: {noise_med:.1f} dBFS (from {noise_src}), speech threshold {thr:.1f} dBFS")

    # how far outside a logged window speech may still belong to it: tight when the prompter recorded the audio
    # itself (positions accurate to ~15 ms), wider for chirp/envelope sync
    if sync["method"].startswith("audio clock"):
        search_before, search_after = 0.03, 0.03
    else:
        search_before, search_after = SEARCH_BEFORE, SEARCH_AFTER

    # 4. takes
    for w in wins:
        w["status"] = {"next": "accepted", "redo": "redo", "back": "back", "skip": "skipped",
                       "pause": "paused"}.get(w["end_event"], "unfinished")
    keep = {}
    for w in wins:
        if w["status"] == "accepted":
            if w["item_id"] in keep:
                keep[w["item_id"]]["status"] = "superseded"
            keep[w["item_id"]] = w

    # 5-6. cut + measure
    full = decode(audio_path, None, pan=("mix" if chan == "mix" else chan))
    fsr = info["sr"]
    order_text = {}
    snap = os.path.join(sdir, "reading_order_snapshot.tsv")
    if os.path.exists(snap):
        with open(snap, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"):
                order_text[r["item_id"]] = r
    rows = []
    for iid, w in sorted(keep.items(), key=lambda kv: kv[1]["t_show"]):
        cands = [w] + [p for p in reversed(wins) if p["item_id"] == iid and p["status"] == "paused"
                       and p["t_show"] < w["t_show"]]
        found = None
        for c in cands:
            ws, we = to_audio(c["t_show"]), to_audio(c["t_end"])
            sb = speech_bounds(e_db, thr, ws - search_before, we + search_after)
            if sb:
                found = (c, ws, we, sb)
                break
        flags = []
        r = {"item_id": iid, "set": order_text.get(iid, {}).get("set", ""), "take": w["take"],
             "expected": w["text"], "shown_text": order_text.get(iid, {}).get("text", "")}
        if not found:
            flags.append("no_speech")
            r.update(flags=" ".join(flags), file="")
            rows.append(r)
            continue
        c, ws, we, (on, off) = found
        if c is not w:
            flags.append("from_paused_take")
        lo, hi = ws - search_before, we + search_after
        cs = max(lo, on - PAD_BEFORE)
        cs = max(cs, min(ws + RELEASE_GUARD, on - 0.05))   # skip the release click unless speech began right away
        ce = min(hi, off + PAD_AFTER)
        if off < we - KEY_GUARD:
            ce = min(ce, we - KEY_GUARD)
        if on - lo < 0.03:
            flags.append("starts_at_window_edge")
        if hi - off < 0.03:
            flags.append("ends_at_window_edge")
        i0, i1 = max(0, int(cs * fsr)), min(len(full), int(ce * fsr))
        clip = full[i0:i1].astype(np.float64)
        fade = min(int(0.005 * fsr), len(clip) // 4)
        if fade > 0:
            ramp = np.linspace(0, 1, fade)
            clip[:fade] *= ramp
            clip[-fade:] *= ramp[::-1]
        fname = f"{iid}.wav"
        write_wav24(os.path.join(clip_dir, fname), clip, fsr)

        sp = full[int(on * fsr):int(off * fsr)].astype(np.float64)
        peak = float(db(np.max(np.abs(clip)))) if len(clip) else -120.0
        n_clip = int(np.sum(np.abs(clip) >= 0.999))
        rms = float(db(np.sqrt(np.mean(sp * sp)))) if len(sp) else -120.0
        snr = rms - noise_med
        if n_clip > 2:
            flags.append("clipping")
        elif peak > HOT_PEAK_DB:
            flags.append("hot_peak")
        if rms < LOW_LEVEL_DB:
            flags.append("quiet")
        if snr < LOW_SNR_DB:
            flags.append("low_snr")
        if off - on < 0.4:
            flags.append("very_short")
        if off - on > 20:
            flags.append("very_long")
        r.update(file=fname, audio_start=round(cs, 3), audio_end=round(ce, 3), clip_s=round(ce - cs, 3),
                 speech_s=round(off - on, 3), lead_s=round(on - ws, 3), tail_s=round(we - off, 3),
                 peak_dbfs=round(peak, 1), clipped_samples=n_clip, speech_rms_dbfs=round(rms, 1),
                 snr_db=round(snr, 1), flags=" ".join(flags), _x16=(on, off, cs, ce))
        rows.append(r)
    del full
    print(f"Cut {sum(1 for r in rows if r.get('file'))} clips "
          f"({sum(1 for w in wins if w['status'] == 'redo')} redos, "
          f"{sum(1 for w in wins if w['status'] == 'superseded')} superseded takes dropped)")

    # 6b. whisper
    whisper_note = "skipped (--no-whisper)"
    if not args.no_whisper:
        model, err = load_whisper(args.whisper_model, args.device)
        if model is None:
            whisper_note = err
            note("Whisper check skipped: " + err)
        else:
            whisper_note = f"{args.whisper_model} on {args.device}"
            tw = time.time()
            todo = [r for r in rows if r.get("file")]
            for k, r in enumerate(todo, 1):
                _, _, cs, ce = r["_x16"]
                seg = x16[int(cs * ANALYSIS_SR):int(ce * ANALYSIS_SR)].astype(np.float32)
                segs, _ = model.transcribe(seg, language="en", beam_size=5, condition_on_previous_text=False,
                                           without_timestamps=True, vad_filter=False)
                heard = " ".join(s.text.strip() for s in segs).strip()
                e = text_error(heard, [r["expected"], r["shown_text"]])
                r["heard"], r["wer"] = heard, round(e, 3)
                if e > WER_BAD:
                    r["flags"] = (r["flags"] + " text_mismatch").strip()
                elif e > WER_CHECK:
                    r["flags"] = (r["flags"] + " text_check").strip()
                if k % 25 == 0 or k == len(todo):
                    el = time.time() - tw
                    print(f"  Whisper {k}/{len(todo)} ({el:.0f} s, about {el / k * (len(todo) - k) / 60:.0f} min "
                          f"left)", flush=True)

    # 7. reports
    cols = ["item_id", "set", "take", "file", "audio_start", "audio_end", "clip_s", "speech_s", "lead_s", "tail_s",
            "peak_dbfs", "clipped_samples", "speech_rms_dbfs", "snr_db", "wer", "flags", "expected", "heard"]
    with open(os.path.join(out, "report.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    good = [r for r in rows if r.get("file")]
    flagged = [r for r in rows if r.get("flags")]
    speech_min = sum(r["speech_s"] for r in good) / 60
    clip_min = sum(r["clip_s"] for r in good) / 60
    reading_s = meta.get("reading_seconds") or (ev.get("session_end", 0) - (rt1 or 0))
    flag_counts = {}
    for r in flagged:
        for fl in r["flags"].split():
            flag_counts[fl] = flag_counts.get(fl, 0) + 1
    lead = np.array([r["lead_s"] for r in good]) if good else np.array([0.0])
    tail = np.array([r["tail_s"] for r in good]) if good else np.array([0.0])
    summary = {
        "session": meta.get("session"), "audio": audio_path, "audio_info": info, "channel": chan,
        "sync": {k: v for k, v in sync.items()}, "noise_floor_dbfs": round(noise_med, 1),
        "noise_source": noise_src, "speech_threshold_dbfs": round(thr, 1),
        "lines_logged": len({w["item_id"] for w in wins}), "clips": len(good),
        "speech_minutes": round(speech_min, 2), "clip_minutes": round(clip_min, 2),
        "reading_minutes": round(reading_s / 60, 2) if reading_s else None,
        "speech_per_reading_minute": round(speech_min / (reading_s / 60), 3) if reading_s else None,
        "median_lead_s": round(float(np.median(lead)), 3), "median_tail_s": round(float(np.median(tail)), 3),
        "median_peak_dbfs": round(float(np.median([r["peak_dbfs"] for r in good])), 1) if good else None,
        "median_snr_db": round(float(np.median([r["snr_db"] for r in good])), 1) if good else None,
        "flag_counts": flag_counts, "whisper": whisper_note,
        "median_wer": round(float(np.median([r["wer"] for r in good if "wer" in r])), 3)
        if any("wer" in r for r in good) else None,
        "notes": notes, "runtime_s": round(time.time() - T0, 1),
    }
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))

    lines = [
        f"Session: {summary['session']}   audio: {os.path.basename(audio_path)} ({info['sr']} Hz, "
        f"{info['channels']} ch, {info['bits'] or '?'} bit), channel used: {chan}",
        f"Sync: {sync['method']}" + (f", clock drift {sync['drift_ppm']:+.1f} ppm" if "drift_ppm" in sync else "")
        + (f", max jitter {sync['max_residual_ms']:.1f} ms" if "max_residual_ms" in sync else ""),
        f"Noise floor: {noise_med:.1f} dBFS ({noise_src}); speech threshold {thr:.1f} dBFS",
        f"Clips: {len(good)} of {summary['lines_logged']} lines; speech {speech_min:.1f} min, clips {clip_min:.1f} min"
        + (f", reading time {reading_s / 60:.1f} min ({summary['speech_per_reading_minute']:.2f} min of speech "
           f"per minute at the mic)" if reading_s else ""),
        f"Median speech level {np.median([r['speech_rms_dbfs'] for r in good]):.1f} dBFS, median peak "
        f"{summary['median_peak_dbfs']} dBFS, median SNR {summary['median_snr_db']} dB" if good else "No clips.",
        f"Median gap from line shown to speech start {summary['median_lead_s']:.2f} s, from speech end to key "
        f"press {summary['median_tail_s']:.2f} s",
        f"Whisper: {whisper_note}" + (f", median WER {summary['median_wer']:.3f}" if summary["median_wer"]
                                      is not None else ""),
        "Flags: " + (", ".join(f"{k} {v}" for k, v in sorted(flag_counts.items())) if flag_counts else "none"),
    ] + [f"Note: {n}" for n in notes]
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    write_review(os.path.join(out, "review.html"), summary, lines, rows, flagged, args.review_sample)
    print("\n".join(lines))
    print(f"Wrote {out}\\ (report.csv, summary.txt, review.html, clips\\) in {time.time() - T0:.0f} s")


def write_review(path, summary, lines, rows, flagged, n_sample):
    ok = [r for r in rows if r.get("file") and not r.get("flags")]
    # small Whisper differences below the flag threshold: often Whisper's spelling of a name, sometimes a real
    # one-word slip ("straight after" for "right after") that would put a wrong word in the transcript
    minor = [r for r in ok if r.get("wer", 0) > 0]
    rest = [r for r in ok if r.get("wer", 0) == 0]
    sample = random.Random(0).sample(rest, min(n_sample, len(rest)))

    def tr(r):
        player = (f'<audio controls preload="none" src="clips/{html.escape(r["file"])}"></audio>'
                  if r.get("file") else "<em>no clip</em>")
        flags = " ".join(f'<span class="flag">{html.escape(f)}</span>' for f in r.get("flags", "").split())
        w = f'{r["wer"]:.2f}' if "wer" in r else ""
        return (f"<tr><td>{player}</td><td class='id'>{html.escape(r['item_id'])}<br><small>take {r['take']}"
                f"</small></td><td>{html.escape(r['expected'])}</td><td>{html.escape(r.get('heard', ''))}</td>"
                f"<td>{w}</td><td>{flags}</td></tr>")

    head = "<tr><th>listen</th><th>line</th><th>expected</th><th>Whisper heard</th><th>WER</th><th>flags</th></tr>"
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Session review</title>
<style>
:root {{ --bg:#fff; --fg:#1b1b1b; --dim:#666; --line:#ddd; --flag:#b3261e; --flagbg:#fde7e4; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#111; --fg:#eee; --dim:#999; --line:#333; --flag:#ffb4a8;
  --flagbg:#3b1d1a; }} }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.45 system-ui, sans-serif; margin:0; padding:24px 16px; }}
main {{ max-width:1200px; margin:0 auto; }}
h1 {{ font-size:22px; margin:0 0 12px; }} h2 {{ font-size:17px; margin:28px 0 8px; }}
pre {{ white-space:pre-wrap; background:transparent; border:1px solid var(--line); padding:12px; border-radius:6px; }}
table {{ border-collapse:collapse; width:100%; }} td, th {{ border-bottom:1px solid var(--line); padding:6px 8px;
  vertical-align:top; text-align:left; }}
th {{ color:var(--dim); font-weight:600; }} td.id {{ font-family:ui-monospace, monospace; white-space:nowrap; }}
audio {{ width:220px; height:32px; }} .flag {{ display:inline-block; background:var(--flagbg); color:var(--flag);
  border-radius:4px; padding:0 6px; margin:0 4px 4px 0; font-size:13px; }}
.wrap {{ overflow-x:auto; }} small {{ color:var(--dim); }}
</style></head><body><main>
<h1>Session review: {html.escape(str(summary.get('session')))}</h1>
<pre>{html.escape(chr(10).join(lines))}</pre>
<h2>Room tone (what the background noise sounds like)</h2>
<audio controls preload="none" src="roomtone.wav"></audio>
<h2>Flagged clips ({len(flagged)})</h2>
<div class="wrap"><table>{head}{''.join(tr(r) for r in flagged) or '<tr><td colspan=6>None.</td></tr>'}</table></div>
<h2>Small text differences, not flagged ({len(minor)})</h2>
<p><small>Whisper heard a word or two differently. Usually its own spelling of a name; sometimes a real slip, which
would leave a wrong word in the transcript. A quick listen.</small></p>
<div class="wrap"><table>{head}{''.join(tr(r) for r in minor) or '<tr><td colspan=6>None.</td></tr>'}</table></div>
<h2>Random sample of other unflagged clips ({len(sample)})</h2>
<div class="wrap"><table>{head}{''.join(tr(r) for r in sample)}</table></div>
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


if __name__ == "__main__":
    main()
