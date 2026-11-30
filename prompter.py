"""Reading prompter + recorder for building a voice dataset (e.g. to fine-tune a TTS model on your voice).

Shows one line at a time, full screen, black background, records the microphone, and logs exactly where in the
recording each line was on screen, so the recording can be cut into one clip per line afterwards
(cut_session.py).

Recording: the mic (default: the system's default input, or "device" in local_settings.json, or --device) is
recorded into <session>/raw/recording.wav (48 kHz, 24-bit mono). On Windows it uses WASAPI exclusive mode, which
bypasses Windows audio effects (some of them gate quiet audio to digital silence and would clip soft word
starts/ends); it falls back to shared mode, with a warning, if another app holds the mic. Every log event also
stores its position in the recording ("audio_s"), taken from the audio clock, so no sync signal is needed.
The intro screen is a live mic check: level meter, peak hold, room noise (above 90 Hz, so mains hum doesn't
count), speech-above-noise, and warnings for digital silence and clipping. While reading, a small meter and a
REC indicator stay on screen.

With --external-recorder the app records nothing and plays a sync chirp at the start and the end instead
(for a separate recorder; the cutter finds the chirps; Windows only).

Keys while reading:
  Space / Right / Down / PageDown   line done, next line (a presenter clicker's "next" works too)
  R                                 redo: the last attempt was bad, read the same line again
  Left / Up / PageUp / Backspace    back to the previous line (to re-read it; the newest take wins)
  S                                 skip this line for good (e.g. a word you can't say)
  P                                 pause / resume (talk, drink, cough freely while paused)
  Esc                               end the session (asks for confirmation)

Files (output folder: ./voice/, or "out" in local_settings.json, or --out):
  progress.json                     which lines are done (shared by all sessions; resume is automatic)
  sessions/session_NN/raw/recording.wav   the recording (original; never edit it)
  sessions/session_NN/log.csv       every event: t = seconds since the session started, audio_s = position in
                                    recording.wav
  sessions/session_NN/session.json  session metadata (device, sample rate, lines read, dropouts, ...)
  mic_checks/                       the last 20 s heard before each session (or before quitting the intro)

local_settings.json (optional, next to this file, not committed), e.g.:
  {"device": "USB", "out": "D:\\\\voice-data"}

Usage:
  python prompter.py                     start the next session
  python prompter.py --rehearse          practice run: goes to voice/rehearsal/, progress is not updated
  python prompter.py --start own_c0001   start at a given line
  python prompter.py --device "USB"      record the first input whose name contains "USB"
  python prompter.py --list-devices      show the input devices and exit
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import shutil
import struct
import sys
import time
import tkinter as tk
import tkinter.font as tkfont
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ORDER = os.path.join(HERE, "reading", "reading_order.tsv")
SETTINGS_PATH = os.path.join(HERE, "local_settings.json")
VERSION = 2


def load_settings():
    if os.path.exists(SETTINGS_PATH):
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def ensure_order(order_path):
    """(Re)build the reading order when it's missing or older than one of its source texts."""
    if os.path.abspath(order_path) != os.path.abspath(DEFAULT_ORDER):
        return
    sys.path.insert(0, HERE)
    import build_reading_order as bro
    stale = not os.path.exists(order_path) or any(
        os.path.getmtime(s) > os.path.getmtime(order_path) for s in bro.sources() if os.path.exists(s))
    if stale:
        print("Building the reading order from the texts in reading/ ...")
        bro.main(quiet=True)

BG, FG, DIM, INFO, AMBER, RED, GREEN = "#000000", "#FFFFFF", "#5C5C5C", "#8C8C8C", "#E8B04A", "#E05A5A", "#5BC07A"
HALF = "#808080"      # FG at 50% opacity on BG (Tk canvas text has no alpha): the next-line preview
METER_BG = "#1E1E1E"
WARN_MIN, MAX_MIN = 40, 45
ROOM_TONE_S = 10
METER_FLOOR_DB = -60.0
TARGET_PEAK = (-24.0, -6.0)      # where speech peaks should land
TARGET_SNR = 35.0                # speech peaks should be at least this far above the room noise

# Sync chirp (only used with --external-recorder): two linear sweeps, easy to find by cross-correlation.
CHIRP = {"sr": 44100, "f0": 600.0, "f1": 3000.0, "sweep_s": 0.4, "gap_s": 0.2, "count": 2, "amp": 0.5}


def chirp_wav_bytes(spec=CHIRP):
    sr, n = spec["sr"], int(spec["sr"] * spec["sweep_s"])
    fade = int(0.01 * sr)
    k = (spec["f1"] - spec["f0"]) / spec["sweep_s"]
    sweep = []
    for i in range(n):
        t = i / sr
        env = min(1.0, i / fade, (n - 1 - i) / fade)
        sweep.append(spec["amp"] * env * math.sin(2 * math.pi * (spec["f0"] * t + 0.5 * k * t * t)))
    gap = [0.0] * int(sr * spec["gap_s"])
    samples = []
    for c in range(spec["count"]):
        samples += sweep + (gap if c < spec["count"] - 1 else [])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, s)) * 32767)) for s in samples))
    return buf.getvalue()


def load_order(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"))
    for r in rows:
        r["pos"], r["glen"] = int(r["pos"]), int(r["glen"])
    return rows


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def nice_path(path):
    """Path relative to the TTS folder when possible (falls back to absolute, e.g. on another drive)."""
    try:
        return os.path.relpath(path, HERE)
    except ValueError:
        return path


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class EventLog:
    """CSV log, flushed and synced on every event, so a crash loses nothing."""

    def __init__(self, path, pos_fn=None):
        self.t0 = time.perf_counter()
        self.pos_fn = pos_fn
        self.f = open(path, "w", encoding="utf-8", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "event", "idx", "item_id", "take", "detail", "audio_s"])

    def now(self):
        return time.perf_counter() - self.t0

    def write(self, event, idx="", item_id="", take="", detail="", t=None):
        pos = self.pos_fn() if self.pos_fn else None
        self.w.writerow([f"{self.now() if t is None else t:.4f}", event, idx, item_id, take, detail,
                         "" if pos is None else f"{pos:.4f}"])
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.f.close()


class Prompter:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.order = load_order(args.order)
        self.by_id = {r["item_id"]: r for r in self.order}
        self.out = args.out
        os.makedirs(self.out, exist_ok=True)
        self.progress_path = os.path.join(self.out, "progress.json")
        self.progress = self._load_progress()
        self.order_sha = sha1_file(args.order)

        if args.rehearse:
            self.session_name = "rehearsal_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.session_dir = os.path.join(self.out, "rehearsal", self.session_name)
        else:
            sess_root = os.path.join(self.out, "sessions")
            os.makedirs(sess_root, exist_ok=True)
            n = 1 + max([int(d.split("_")[1]) for d in os.listdir(sess_root)
                         if d.startswith("session_") and d.split("_")[1].isdigit()] or [0])
            self.session_name = f"session_{n:02d}"
            self.session_dir = os.path.join(sess_root, self.session_name)

        if args.start:
            if args.start not in self.by_id:
                sys.exit(f"--start: unknown item id {args.start}")
            self.idx = int(self.by_id[args.start]["idx"])
        else:
            self.idx = self._first_undone(0)
        self.start_idx = self.idx
        self.take = 1
        self.state = "intro"
        self.log = None
        self.t_reading = None
        self.n_next = self.n_redo = self.n_skip = 0
        self.flash_job = None
        self.flash_msg = None
        self.meter_items = {}

        # microphone
        self.rec = None
        self.rec_error = None
        if not args.external_recorder:
            try:
                import audio_rec
                self.rec = audio_rec.Recorder(args.device, sr=args.samplerate, exclusive=not args.shared)
                self.rec.start()
            except ImportError:
                self.rec_error = ("The 'sounddevice' package is missing.\n"
                                  "Install the requirements (pip install -r requirements.txt) and start the prompter "
                                  "with that Python.")
            except Exception as ex:
                self.rec_error = f"Could not open the microphone:\n{ex}"

        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0, cursor="none")
        self.canvas.pack(fill="both", expand=True)
        root.bind("<Key>", self.on_key)
        root.bind("<Configure>", lambda e: self.redraw())
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(200, self.redraw)
        self.root.after(1000, self.tick)
        self.root.after(250, self.meter_tick)

    # ---------- progress ----------
    def _load_progress(self):
        if os.path.exists(self.progress_path):
            with open(self.progress_path, encoding="utf-8") as f:
                return json.load(f)
        return {"version": VERSION, "done": {}, "skipped": {}}

    def _save_progress(self):
        if self.args.rehearse:
            return
        self.progress["updated"] = dt.datetime.now().isoformat(timespec="seconds")
        write_json(self.progress_path, self.progress)

    def _is_done(self, i):
        iid = self.order[i]["item_id"]
        return iid in self.progress["done"] or iid in self.progress["skipped"]

    def _first_undone(self, start):
        for i in range(start, len(self.order)):
            if not self._is_done(i):
                return i
        return len(self.order)

    def n_done(self):
        return sum(1 for r in self.order if self._is_done(int(r["idx"])))

    # ---------- fonts / layout ----------
    def fonts(self):
        h = max(400, self.canvas.winfo_height())
        if getattr(self, "_fonts_h", None) == h:
            return self._fonts
        fam = "Segoe UI" if sys.platform == "win32" else "Helvetica"
        self._fonts_h = h
        self._fonts = {
            "main": tkfont.Font(family=fam, size=-int(h * 0.052)),
            "ctx": tkfont.Font(family=fam, size=-int(h * 0.034)),
            "next": tkfont.Font(family=fam, size=-int(h * 0.027)),
            "hint": tkfont.Font(family=fam, size=-int(h * 0.032)),
            "info": tkfont.Font(family=fam, size=-int(h * 0.022)),
            "big": tkfont.Font(family=fam, size=-int(h * 0.075), weight="bold"),
        }
        return self._fonts

    def stack(self, parts, w, h, top=None):
        """parts: list of (text, font, color, gap_before). Draw them centred as one vertical block.
        Returns the y coordinate of the block's bottom."""
        ids, heights = [], []
        for text, font, color, gap in parts:
            i = self.canvas.create_text(w / 2, 0, text=text, font=font, fill=color, width=w * 0.84,
                                        justify="center", anchor="n")
            x0, y0, x1, y1 = self.canvas.bbox(i)
            ids.append(i)
            heights.append((y1 - y0, gap))
        total = sum(hh + g for hh, g in heights)
        y = (h - total) / 2 if top is None else top
        for i, (hh, g) in zip(ids, heights):
            y += g
            self.canvas.coords(i, w / 2, y)
            y += hh
        return y

    # ---------- meter ----------
    def draw_meter(self, x0, y0, width, height, labels):
        """Create the meter items (updated ~20x per second by meter_tick)."""
        c = self.canvas
        F = self.fonts()
        it = {"x0": x0, "y0": y0, "w": width, "h": height}
        it["bg"] = c.create_rectangle(x0, y0, x0 + width, y0 + height, fill=METER_BG, outline="")
        lo, hi = self.db_x(TARGET_PEAK[0], x0, width), self.db_x(TARGET_PEAK[1], x0, width)
        it["target"] = c.create_rectangle(lo, y0, hi, y0 + height, fill="#16301E", outline="")
        it["fill"] = c.create_rectangle(x0, y0, x0, y0 + height, fill=GREEN, outline="")
        it["peak"] = c.create_line(x0, y0, x0, y0 + height, fill=FG, width=2)
        if labels:
            for d in (-60, -48, -36, -24, -18, -12, -6, 0):
                x = self.db_x(d, x0, width)
                c.create_line(x, y0 + height, x, y0 + height + 6, fill=DIM)
                c.create_text(x, y0 + height + 8, text=str(d), font=F["info"], fill=DIM, anchor="n")
        self.meter_items = it

    @staticmethod
    def db_x(d, x0, width):
        return x0 + width * min(1.0, max(0.0, (d - METER_FLOOR_DB) / -METER_FLOOR_DB))

    def meter_warning(self, m, advice=True):
        """(text, color) for the current mic state, or None."""
        if m is None:
            return ("No audio arriving from the microphone yet…", AMBER)
        if m["silence_s"] > 1.0:
            if m["mode"] == "shared":
                return ("Pure digital silence between sounds: a Windows effect gates the mic in shared mode. Close "
                        "other apps using the mic (Discord…) and restart the prompter so exclusive mode works", RED)
            return ("The mic is sending pure digital silence: check its mute button / light and gain knob", RED)
        if m["clipping"]:
            return ("Clipping: too loud, turn the mic gain down (or sit a little further back)", RED)
        if m["overflows"]:
            return (f"Audio dropouts: {m['overflows']} (close other heavy programs)", AMBER)
        snr = m["peak_hold_db"] - m["noise_db"]
        if advice and m["peak_hold_db"] > m["noise_db"] + 15 and snr < TARGET_SNR:
            return (f"Speech peaks only {snr:.0f} dB above the room noise (aim for {TARGET_SNR:.0f}+): move the mic "
                    f"closer or make the room quieter. More gain raises the noise too.", AMBER)
        return None

    def meter_tick(self):
        try:
            it = self.meter_items
            if self.rec is not None and it and self.canvas.winfo_exists():
                m = self.rec.meter_state()
                c = self.canvas
                x0, y0, w, h = it["x0"], it["y0"], it["w"], it["h"]
                if m is not None:
                    xr = self.db_x(m["peak_db"], x0, w)
                    col = RED if m["peak_db"] > -3 else AMBER if m["peak_db"] > TARGET_PEAK[1] else GREEN
                    c.coords(it["fill"], x0, y0, xr, y0 + h)
                    c.itemconfig(it["fill"], fill=col)
                    xp = self.db_x(m["peak_hold_db"], x0, w)
                    c.coords(it["peak"], xp, y0, xp, y0 + h)
                if "readout" in it:
                    if m is None:
                        txt = "waiting for audio…"
                    else:
                        def f(d):
                            return "silent" if d < -100 else f"{d:.0f} dBFS"
                        txt = (f"level {f(m['rms_db'])}   ·   peak (last 3 s) {f(m['peak_hold_db'])}   ·   "
                               f"room noise {f(m['noise_db'])}")
                        if m["peak_hold_db"] > m["noise_db"] + 10 and m["noise_db"] > -100:
                            txt += f"   ·   peak above noise {m['peak_hold_db'] - m['noise_db']:.0f} dB"
                    c.itemconfig(it["readout"], text=txt)
                if "warn" in it:
                    wmsg = self.meter_warning(m, advice=self.state == "intro")
                    if wmsg is None and "ok_text" in it:
                        wmsg = (it["ok_text"], INFO)
                    c.itemconfig(it["warn"], text=wmsg[0] if wmsg else "", fill=wmsg[1] if wmsg else INFO)
                if "rec" in it and self.rec.recording:
                    s = int(self.rec.recorded_seconds())
                    c.itemconfig(it["rec"], text=f"●  REC  {s // 60:02d}:{s % 60:02d}")
        except tk.TclError:
            return
        self.root.after(50, self.meter_tick)

    # ---------- screens ----------
    def redraw(self):
        c = self.canvas
        c.delete("all")
        self.meter_items = {}
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50:
            return
        F = self.fonts()
        legend = "Space next   ·   R redo   ·   ← back   ·   S skip   ·   P pause   ·   Esc end"

        if self.state == "intro":
            self.draw_intro(F, w, h)
            return

        if self.state == "sync":
            self.stack([("Sync chirp…", F["big"], AMBER, 0)], w, h)
            return

        if self.state == "roomtone":
            left = max(0, math.ceil(ROOM_TONE_S - (time.perf_counter() - self.roomtone_t0)))
            self.stack([("Room tone: stay silent", F["big"], FG, 0), (str(left), F["big"], AMBER, h * 0.04)], w, h)
            self.draw_flash(F, w, h)
            self.draw_rec_bar(F, w, h)
            return

        if self.state == "done":
            self.stack([("Session saved", F["big"], GREEN, 0), (self.summary_text(), F["hint"], INFO, h * 0.05),
                        ("Press any key to close.", F["hint"], FG, h * 0.06)], w, h)
            self.draw_flash(F, w, h)
            return

        if self.state == "finished_all":
            self.stack([("That was the last line!", F["big"], GREEN, 0),
                        ("Press Esc to end the session.", F["hint"], FG, h * 0.05)], w, h)
            self.draw_header(F, w, h)
            self.draw_rec_bar(F, w, h)
            return

        if self.state == "confirm_end":
            closing = "plays the closing chirp" if self.args.external_recorder else "stops and saves the recording"
            self.stack([("End this session?", F["big"], FG, 0),
                        (f"Y = end ({closing})     any other key = keep reading", F["hint"], INFO, h * 0.04)], w, h)
            return

        if self.state == "paused":
            self.stack([("Paused", F["big"], AMBER, 0), ("Press P to continue", F["hint"], INFO, h * 0.04)], w, h)
            self.draw_header(F, w, h)
            self.draw_rec_bar(F, w, h)
            return

        # reading
        row = self.order[self.idx]
        parts = []
        prev_row = self.order[self.idx - 1] if row["pos"] > 0 else None
        next_row = self.order[self.idx + 1] if row["pos"] < row["glen"] - 1 else None
        if prev_row:
            parts.append((prev_row["text"], F["ctx"], DIM, 0))
        parts.append((row["text"], F["main"], FG, h * 0.035 if prev_row else 0))
        if row["say"]:
            parts.append(("say: " + row["say"], F["hint"], AMBER, h * 0.03))
        if row["note"]:
            parts.append(("note: " + row["note"], F["hint"], AMBER, h * 0.02))
        if next_row:
            parts.append((next_row["text"], F["ctx"], DIM, h * 0.035))
        elif self.idx + 1 < len(self.order):
            # the line after this one, small and half-bright right under the current one, to read ahead
            parts.append((self.order[self.idx + 1]["text"], F["next"], HALF, h * 0.035))
        self.stack(parts, w, h)
        self.draw_header(F, w, h)
        if self.take > 1:
            c.create_text(w / 2, h * 0.11, text=f"take {self.take}", font=F["hint"], fill=RED, anchor="n")
        self.draw_flash(F, w, h)
        c.create_text(w / 2, h - h * 0.03, text=legend, font=F["info"], fill=DIM, anchor="s")
        self.draw_rec_bar(F, w, h)

    def draw_intro(self, F, w, h):
        c = self.canvas
        done, total = self.n_done(), len(self.order)
        where = "all lines are done!" if self.idx >= total else \
            f"starts at line {self.idx + 1:,} of {total:,}  ({self.order[self.idx]['item_id']})"
        title = "Rehearsal (nothing is saved to progress)" if self.args.rehearse else \
            self.session_name.replace("_", " ").title()
        changed = self.progress.get("order_sha1") not in (None, self.order_sha)
        top = h * 0.08
        y = self.stack([(title, F["big"], FG, 0), (f"{done:,} of {total:,} lines done · this session {where}",
                                                    F["ctx"], INFO, h * 0.015)], w, h, top=top)
        if self.args.external_recorder:
            parts = [("Before you start:\n"
                      "1. Recorder: same position, same settings, RECORDING NOW\n"
                      "2. PC speakers on (for the sync chirp), phone on silent\n"
                      "3. After the chirp, stay silent for 10 seconds (room tone)", F["hint"], FG, h * 0.08)]
            if changed:
                parts.append(("Note: reading_order.tsv changed since the last session.", F["hint"], AMBER, h * 0.03))
            parts.append(("Press Enter to start", F["main"], GREEN, h * 0.06))
            self.stack(parts, w, h, top=y)
            return
        if self.rec_error:
            self.stack([("Microphone problem", F["main"], RED, h * 0.08), (self.rec_error, F["hint"], FG, h * 0.03)],
                       w, h, top=y)
            return
        y += h * 0.07
        mode = "exclusive (raw signal)" if self.rec.mode == "exclusive" else "SHARED (Windows effects apply)"
        c.create_text(w / 2, y, text=f"Mic check:  {self.rec.dev_name}   ·   {self.rec.sr // 1000} kHz   ·   {mode}",
                      font=F["hint"], fill=FG if self.rec.mode == "exclusive" else AMBER, anchor="n")
        y += F["hint"].metrics("linespace") * 1.6
        mw, mh = w * 0.62, h * 0.045
        self.draw_meter((w - mw) / 2, y, mw, mh, labels=True)
        y += mh + F["info"].metrics("linespace") * 1.8
        self.meter_items["readout"] = c.create_text(w / 2, y, text="", font=F["hint"], fill=INFO, anchor="n")
        y += F["hint"].metrics("linespace") * 1.5
        self.meter_items["warn"] = c.create_text(w / 2, y, text="", font=F["hint"], fill=INFO, anchor="n",
                                                 width=w * 0.8, justify="center")
        self.meter_items["ok_text"] = (f"Say a sentence at reading volume: peaks in the green zone "
                                       f"({TARGET_PEAK[0]:.0f} to {TARGET_PEAK[1]:.0f} dBFS) and at least "
                                       f"{TARGET_SNR:.0f} dB above the room noise.")
        y += F["hint"].metrics("linespace") * 2.8
        parts = [("Phone on silent · same mic position · Enter starts recording, then 10 s of silence (room tone)",
                  F["info"], INFO, 0)]
        if changed:
            parts.append(("Note: reading_order.tsv changed since the last session.", F["info"], AMBER, h * 0.015))
        parts.append(("Press Enter to start", F["main"], GREEN, h * 0.035))
        self.stack(parts, w, h, top=y)
        self.draw_flash(F, w, h, y_frac=0.9)

    def draw_rec_bar(self, F, w, h):
        """REC indicator + slim meter + warning line at the top centre while recording."""
        if self.rec is None or not self.rec.recording:
            return
        c = self.canvas
        mw, mh = w * 0.16, h * 0.008
        self.draw_meter((w - mw) / 2, h * 0.065, mw, mh, labels=False)
        self.meter_items["rec"] = c.create_text(w / 2, h * 0.03, text="●  REC", font=F["info"], fill=RED, anchor="n")
        self.meter_items["warn"] = c.create_text(w / 2, h * 0.21, text="", font=F["hint"], fill=RED, anchor="n",
                                                 width=w * 0.8, justify="center")

    def draw_flash(self, F, w, h, y_frac=0.17):
        if self.flash_msg and time.perf_counter() < self.flash_msg[2]:
            self.canvas.create_text(w / 2, h * y_frac, text=self.flash_msg[0], font=F["hint"],
                                    fill=self.flash_msg[1], anchor="n", width=w * 0.9, justify="center")

    def draw_header(self, F, w, h):
        c = self.canvas
        i = min(self.idx, len(self.order) - 1)
        row = self.order[i]
        tag = self.session_name.replace("_", " ").title() if not self.args.rehearse else "Rehearsal"
        left = f"{tag}   ·   line {i + 1:,} / {len(self.order):,}   ·   {row['item_id']}   ·   {row['set']}"
        c.create_text(w * 0.03, h * 0.03, text=left, font=F["info"], fill=INFO, anchor="nw")
        if self.t_reading is not None:
            el = time.perf_counter() - self.t_reading
            m, s = divmod(int(el), 60)
            col = RED if m >= MAX_MIN else AMBER if m >= WARN_MIN else INFO
            txt = f"{m:02d}:{s:02d}" + ("   time for a break" if m >= MAX_MIN else "")
            c.create_text(w * 0.97, h * 0.03, text=txt, font=F["info"], fill=col, anchor="ne")
            c.create_text(w * 0.97, h * 0.03 + F["info"].metrics("linespace") * 1.2,
                          text=f"{self.n_next} lines this session", font=F["info"], fill=DIM, anchor="ne")

    def flash(self, text, color, seconds=1.2):
        self.flash_msg = (text, color, time.perf_counter() + seconds)
        self.redraw()
        if self.flash_job:
            self.root.after_cancel(self.flash_job)
        self.flash_job = self.root.after(int(seconds * 1000) + 50, self.redraw)

    def tick(self):
        if self.state in ("reading", "paused", "finished_all"):
            self.redraw()
        self.root.after(1000, self.tick)

    # ---------- session flow ----------
    def save_mic_check(self, name):
        if self.rec is None:
            return None
        d = os.path.join(self.out, "mic_checks")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name + ".wav")
        try:
            self.rec.save_ring(path)
            return path
        except Exception:
            return None

    def begin(self):
        raw = os.path.join(self.session_dir, "raw")
        os.makedirs(raw, exist_ok=True)
        self.meta = {
            "version": VERSION, "session": self.session_name, "rehearsal": bool(self.args.rehearse),
            "started": dt.datetime.now().isoformat(timespec="seconds"),
            "order_file": nice_path(self.args.order), "order_sha1": self.order_sha,
            "start_idx": self.start_idx, "room_tone_s": ROOM_TONE_S,
            "note": "t in log.csv = seconds since the session started (time.perf_counter); "
                    "audio_s = position in raw/recording.wav (audio clock).",
        }
        if self.rec is not None:
            self.meta["mic_check"] = nice_path(self.save_mic_check(self.session_name) or "")
            self.meta.update(recording="raw/recording.wav", device=self.rec.dev_name, host_api=self.rec.api,
                             capture_mode=self.rec.mode, capture_mode_error=self.rec.mode_error,
                             samplerate=self.rec.sr, bits=24)
            self.rec.start_recording(os.path.join(raw, "recording.wav"))
            self.log = EventLog(os.path.join(self.session_dir, "log.csv"), pos_fn=self.rec.position)
        else:
            self.meta.update(chirp=CHIRP, recording="external recorder")
            self.log = EventLog(os.path.join(self.session_dir, "log.csv"))
        write_json(os.path.join(self.session_dir, "session.json"), self.meta)
        try:
            shutil.copy2(self.args.order, os.path.join(self.session_dir, "reading_order_snapshot.tsv"))
        except OSError:
            pass
        self.log.write("session_start", detail=self.meta["started"])
        if self.rec is None:
            self.state = "sync"
            self.redraw()
            self.root.update()
            self.play_chirp("start")
        self.state = "roomtone"
        self.roomtone_t0 = time.perf_counter()
        self.log.write("roomtone_start")
        self.roomtone_tick()

    def roomtone_tick(self):
        if self.state != "roomtone":
            return
        if time.perf_counter() - self.roomtone_t0 >= ROOM_TONE_S:
            self.log.write("roomtone_end")
            self.t_reading = time.perf_counter()
            self.state = "reading"
            self.show()
        else:
            self.redraw()
            self.root.after(200, self.roomtone_tick)

    def play_chirp(self, which):
        t_call = self.log.now()
        if self.args.mute or sys.platform != "win32":
            self.log.write(f"chirp_{which}_skipped", t=t_call, detail="muted" if self.args.mute else "no winsound")
            return
        try:
            import winsound
            winsound.PlaySound(chirp_wav_bytes(), winsound.SND_MEMORY)  # synchronous, ~1 s
            self.log.write(f"chirp_{which}", t=t_call, detail=f"returned_at={self.log.now():.4f}")
        except Exception as ex:  # no audio device etc.: fall back to a clap
            self.log.write(f"chirp_{which}_failed", t=t_call, detail=repr(ex))
            self.flash("No sync chirp: CLAP ONCE now, then stay silent", RED, seconds=4)

    def show(self):
        if self.idx >= len(self.order):
            self.state = "finished_all"
            self.log.write("end_of_list")
            self.redraw()
            return
        row = self.order[self.idx]
        self.log.write("show", self.idx, row["item_id"], self.take, row["transcript"])
        self.redraw()

    def mark(self, kind):
        iid = self.order[self.idx]["item_id"]
        self.progress[kind][iid] = self.session_name
        self.progress["order_sha1"] = self.order_sha
        self._save_progress()

    def on_key(self, e):
        k = e.keysym
        if self.state == "intro":
            if k == "Return" and self.idx < len(self.order) and not self.rec_error:
                if self.rec is not None and not self.rec.heard_anything():
                    self.flash("Not starting: the mic has sent nothing but digital silence so far. Fix the mic first "
                               "(mute button, gain knob), then speak to check the meter.", RED, seconds=5)
                    return
                self.begin()
            elif k == "Escape":
                self.save_mic_check("check_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
                self.quit()
            return
        if self.state in ("sync", "roomtone"):
            return
        if self.state == "done":
            self.quit()
            return
        if self.state == "confirm_end":
            if k.lower() == "y":
                self.end_session()
            else:
                self.state = self.prev_state
                self.redraw()
            return
        if k == "Escape":
            self.prev_state = self.state
            self.state = "confirm_end"
            self.log.write("end_asked")
            self.redraw()
            return
        if self.state == "paused":
            if k.lower() == "p":
                self.state = "reading"
                self.log.write("resume", self.idx)
                self.show()
            return
        if self.state == "finished_all":
            if k in ("Left", "Up", "Prior", "BackSpace"):
                self.go_back()
            return
        # reading
        row = self.order[self.idx]
        if k in ("space", "Right", "Down", "Next"):
            self.log.write("next", self.idx, row["item_id"], self.take)
            self.mark("done")
            self.n_next += 1
            self.idx += 1
            self.take = 1
            self.show()
        elif k.lower() == "r":
            self.log.write("redo", self.idx, row["item_id"], self.take)
            self.n_redo += 1
            self.take += 1
            self.show()
            self.flash("redo: read it again", RED)
        elif k in ("Left", "Up", "Prior", "BackSpace"):
            self.go_back()
        elif k.lower() == "s":
            self.log.write("skip", self.idx, row["item_id"], self.take)
            self.mark("skipped")
            self.n_skip += 1
            self.idx += 1
            self.take = 1
            self.show()
            self.flash("skipped", AMBER)
        elif k.lower() == "p":
            self.state = "paused"
            self.log.write("pause", self.idx, row["item_id"], self.take)
            self.redraw()

    def go_back(self):
        if self.idx == 0:
            return
        self.log.write("back", self.idx, self.order[self.idx]["item_id"] if self.idx < len(self.order) else "",
                       self.take)
        self.idx -= 1
        self.take = 1
        self.state = "reading"
        self.show()
        self.flash("back: read this line again", AMBER)

    def summary_text(self):
        el = (time.perf_counter() - self.t_reading) if self.t_reading else 0
        txt = (f"{self.n_next} lines read, {self.n_redo} redos, {self.n_skip} skipped, "
               f"{int(el // 60)} min {int(el % 60)} s\n{self.n_done():,} of {len(self.order):,} lines done in total\n")
        if self.rec is not None:
            secs = self.meta.get("recorded_seconds", 0)
            txt += (f"Recording: {nice_path(self.session_dir)}\\raw\\recording.wav ({secs / 60:.1f} min"
                    + (f", {self.meta.get('dropouts')} dropouts" if self.meta.get("dropouts") else "") + ")\n"
                    f"Next: python cut_session.py \"{self.session_dir}\"")
        else:
            txt += f"Stop the recorder now, then copy its file into {nice_path(self.session_dir)}\\raw\\"
        return txt

    def end_session(self):
        self.log.write("session_end_requested")
        if self.rec is None:
            self.state = "sync"
            self.redraw()
            self.root.update()
            self.play_chirp("end")
        self.log.write("session_end")
        self.meta.update({
            "ended": dt.datetime.now().isoformat(timespec="seconds"), "end_idx": self.idx,
            "lines_next": self.n_next, "redos": self.n_redo, "skips": self.n_skip,
            "reading_seconds": round(time.perf_counter() - self.t_reading, 1) if self.t_reading else 0,
        })
        if self.rec is not None:
            time.sleep(0.3)   # let the last audio blocks arrive
            self.meta["recorded_seconds"] = round(self.rec.stop_recording(), 2)
            self.meta["dropouts"] = self.rec.overflows
            self.meta["audio_clock_ok"] = bool(self.rec.adc_ok)
        write_json(os.path.join(self.session_dir, "session.json"), self.meta)
        self.log.close()
        self.log = None
        self.state = "done"
        self.redraw()

    def quit(self):
        if self.rec is not None:
            self.rec.close()
        self.root.destroy()

    def on_close(self):
        if self.log is not None:
            self.log.write("window_closed")
            self.end_session()
        self.quit()


def main(argv=None):
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", default=DEFAULT_ORDER)
    ap.add_argument("--out", default=settings.get("out") or os.path.join(HERE, "voice"),
                    help="output folder (default: ./voice, or 'out' in local_settings.json)")
    ap.add_argument("--start", help="item_id to start at")
    ap.add_argument("--rehearse", action="store_true", help="practice run; progress is not updated")
    ap.add_argument("--device", default=settings.get("device"),
                    help="part of the input device name (default: 'device' in local_settings.json, else the "
                         "system's default input)")
    ap.add_argument("--list-devices", action="store_true", help="list the input devices and exit")
    ap.add_argument("--samplerate", type=int, default=48000)
    ap.add_argument("--shared", action="store_true",
                    help="WASAPI shared mode (Windows audio effects apply); default is exclusive mode (raw signal)")
    ap.add_argument("--external-recorder", action="store_true",
                    help="record nothing; play sync chirps for a separate recorder instead")
    ap.add_argument("--mute", action="store_true", help="no sync chirp (testing only)")
    ap.add_argument("--windowed", metavar="WxH", help="window instead of full screen (testing only)")
    args = ap.parse_args(argv)
    args.order, args.out = os.path.abspath(args.order), os.path.abspath(args.out)
    sys.path.insert(0, HERE)
    if args.list_devices:
        import audio_rec
        default = audio_rec.find_device(None)
        for i, name, api, sr in audio_rec.list_inputs():
            mark = "  <- default" if default and i == default[0] else ""
            print(f"{i:>3}  {name}  ({api}, {int(sr)} Hz){mark}")
        sys.exit(0)
    ensure_order(args.order)

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
    root = tk.Tk()
    root.title("Voice dataset recorder")
    root.configure(bg=BG)
    if args.windowed:
        root.geometry(args.windowed + "+40+40")
    else:
        root.attributes("-fullscreen", True)
    app = Prompter(root, args)
    root.focus_force()
    return root, app


if __name__ == "__main__":
    r, _ = main()
    r.mainloop()
