"""Microphone recording for the prompter: a background input stream that

  * writes a 24-bit WAV while recording, patching the header every second so a crash still leaves a valid file,
  * knows, for any moment, the position in that file (from the audio clock), so every log event can be placed
    exactly in the recording (no sync chirp needed),
  * keeps live meter data (level, peak hold, clipping, stretches of exact digital silence, dropouts),
  * keeps the last few seconds in memory, so a mic check can be saved without starting a session.

Needs the `sounddevice`, `numpy` and `scipy` packages (see requirements.txt).
"""
import collections
import queue
import struct
import threading
import time

import numpy as np

PREFERRED_API = "Windows WASAPI"
SILENCE_LIN = 10 ** (-90 / 20)     # below this, a block counts as digital silence
METER_HP_HZ = 90                   # meter high-pass (removes 50 Hz mains hum; voice sits above ~85 Hz)


def list_inputs():
    import sounddevice as sd
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, d["name"], sd.query_hostapis(d["hostapi"])["name"], d["default_samplerate"]))
    return out


def find_device(query):
    """First input device whose name contains `query` (case-insensitive), preferring WASAPI.
    query=None: the system's default input (its WASAPI version on Windows, where the default is reported through
    MME, whose device names are cut at 31 characters)."""
    import sounddevice as sd
    inputs = list_inputs()
    if query is None:
        try:
            default = sd.query_devices(kind="input")
        except Exception:
            return None
        name = default["name"]
        cands = [d for d in inputs if d[1] == name or (len(name) >= 31 and d[1].startswith(name))]
    else:
        cands = [d for d in inputs if query.lower() in d[1].lower()]
    if not cands:
        return None
    cands.sort(key=lambda d: (d[2] != PREFERRED_API, d[0]))
    return cands[0]


class WavWriter:
    """PCM WAV writer (mono, 24-bit) that keeps the RIFF/data sizes correct while the file grows."""

    def __init__(self, path, sr, patch_every_s=1.0):
        self.f = open(path, "wb")
        self.sr = sr
        self.n_bytes = 0
        self.patch_every = patch_every_s
        self.last_patch = time.monotonic()
        block_align = 3
        self.f.write(b"RIFF" + struct.pack("<I", 36) + b"WAVE")
        self.f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * block_align, block_align, 24))
        self.f.write(b"data" + struct.pack("<I", 0))

    def write(self, x):
        i = np.round(np.clip(x, -1.0, 1.0) * 8388607.0).astype("<i4")
        b = i.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        self.f.write(b)
        self.n_bytes += len(b)
        if time.monotonic() - self.last_patch > self.patch_every:
            self.patch()

    def patch(self):
        pos = self.f.tell()
        self.f.seek(4)
        self.f.write(struct.pack("<I", 36 + self.n_bytes))
        self.f.seek(40)
        self.f.write(struct.pack("<I", self.n_bytes))
        self.f.seek(pos)
        self.f.flush()
        self.last_patch = time.monotonic()

    def close(self):
        self.patch()
        self.f.close()

    @property
    def seconds(self):
        return self.n_bytes / 3 / self.sr


class Recorder:
    def __init__(self, device_query=None, sr=48000, keep_s=20.0, block_s=0.01, exclusive=True):
        import sounddevice as sd
        dev = find_device(device_query)
        if dev is None:
            what = f"matching {device_query!r}" if device_query else "(no default input)"
            raise RuntimeError(f"No input device {what}. Inputs: "
                               + "; ".join(sorted({d[1] for d in list_inputs()})))
        self.dev_index, self.dev_name, self.api, _ = dev
        self.sr = sr
        self.block = int(sr * block_s)
        self.lock = threading.Lock()
        self.frames = 0                    # frames received since the stream started
        self.last_block = (0, 0.0)         # (first frame of the latest block, its ADC time on the stream clock)
        self.adc_ok = True
        # meter data per 10 ms block: (peak, rms) of the signal high-passed at 90 Hz, plus the raw peak (clipping).
        # The high-pass removes the 50 Hz mains hum this mic picks up, so "room noise" means the real noise floor.
        from scipy import signal as _sig
        self._sig = _sig
        self.hp_sos = _sig.butter(4, METER_HP_HZ, "hp", fs=sr, output="sos")
        self.hp_zi = np.zeros((self.hp_sos.shape[0], 2))
        self.meter = collections.deque(maxlen=int(20.0 / block_s))     # (peak_hp, rms_hp, peak_raw), last 20 s
        self.hold_blocks = int(3.0 / block_s)                          # peak hold over the last 3 s
        self.ring = collections.deque(maxlen=int(keep_s / block_s))    # last keep_s seconds of audio
        self.zero_frames = 0               # length of the current run of exact-zero samples
        self.overflows = 0
        self.callback_errors = 0
        self.q = queue.Queue()
        self.writer = None
        self.rec_start_frame = None
        self.recording = False
        self.writer_thread = None
        # WASAPI exclusive mode takes the raw signal from the driver and bypasses Windows audio effects (APOs).
        # Some of those effects (noise suppression packs) gate everything quiet to digital silence in shared mode,
        # which would clip soft word starts and ends. Shared mode is only the fallback (e.g. another app holds
        # the mic); the prompter shows which mode is active.
        self.mode, self.mode_error = "shared", None
        self.stream = None
        if self.api == PREFERRED_API and exclusive:
            try:
                self.stream = sd.InputStream(device=self.dev_index, samplerate=sr, channels=1, dtype="float32",
                                             blocksize=self.block, callback=self._callback,
                                             extra_settings=sd.WasapiSettings(exclusive=True))
                self.mode = "exclusive"
            except Exception as ex:
                self.mode_error = str(ex)
        if self.stream is None:
            self.stream = sd.InputStream(device=self.dev_index, samplerate=sr, channels=1, dtype="float32",
                                         blocksize=self.block, callback=self._callback)

    # ---- stream ----
    def start(self):
        try:
            self.stream.start()
        except Exception as ex:
            if self.mode != "exclusive":
                raise
            import sounddevice as sd
            self.mode_error = str(ex)
            try:
                self.stream.close()
            except Exception:
                pass
            self.stream = sd.InputStream(device=self.dev_index, samplerate=self.sr, channels=1, dtype="float32",
                                         blocksize=self.block, callback=self._callback)
            self.mode = "shared"
            self.stream.start()

    def close(self):
        if self.recording:
            self.stop_recording()
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass

    def _callback(self, indata, frames, time_info, status):
        try:
            if status.input_overflow:
                self.overflows += 1
            x = indata[:, 0].copy()
            adc = float(time_info.inputBufferAdcTime or 0.0)
            with self.lock:
                start = self.frames
                prev_start, prev_adc = self.last_block
                if adc <= 0 or (start > 0 and adc <= prev_adc):
                    self.adc_ok = False
                self.last_block = (start, adc)
                self.frames += frames
                rec = self.recording and start >= self.rec_start_frame
            a = np.abs(x)
            y, self.hp_zi = self._sig.sosfilt(self.hp_sos, x.astype(np.float64), zi=self.hp_zi)
            if frames:
                self.meter.append((float(np.abs(y).max()), float(np.sqrt(np.mean(y * y))), float(a.max())))
            self.ring.append(x)
            # "digital silence": nothing above -90 dBFS (a muted device gives exact zeros or float dust like
            # -160 dBFS through WASAPI; a real mic's own noise is always far louder)
            loud = np.flatnonzero(a > SILENCE_LIN)
            if len(loud) == 0:
                self.zero_frames += frames
            else:
                self.zero_frames = frames - 1 - loud[-1]
            if rec:
                self.q.put(x)
        except Exception:
            self.callback_errors += 1

    # ---- position (seconds into the recording file, for the event log) ----
    def position(self):
        if self.rec_start_frame is None:
            return None
        with self.lock:
            start, adc = self.last_block
            frames = self.frames
            adc_ok = self.adc_ok
        pos = frames
        if adc_ok and adc > 0:
            try:
                now = self.stream.time
                p = start + (now - adc) * self.sr
                if start <= p <= frames + self.block * 4:
                    pos = p
            except Exception:
                pass
        return (pos - self.rec_start_frame) / self.sr

    # ---- recording ----
    def start_recording(self, path):
        self.writer = WavWriter(path, self.sr)
        with self.lock:
            self.rec_start_frame = self.frames
            self.recording = True
        self.writer_thread = threading.Thread(target=self._drain, daemon=True)
        self.writer_thread.start()

    def _drain(self):
        while self.recording or not self.q.empty():
            try:
                x = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            self.writer.write(x)

    def stop_recording(self):
        with self.lock:
            self.recording = False
        if self.writer_thread:
            self.writer_thread.join(timeout=5)
        secs = self.writer.seconds if self.writer else 0.0
        if self.writer:
            self.writer.close()
        self.writer = None
        return secs

    def recorded_seconds(self):
        return self.writer.seconds if self.writer else 0.0

    # ---- meter ----
    def meter_state(self):
        m = snapshot(self.meter)
        if not m:
            return None
        arr = np.asarray(m, dtype=np.float64)          # (n, 3): peak_hp, rms_hp, peak_raw per 10 ms block
        recent = arr[-10:]                             # last 100 ms
        peak_now = float(recent[:, 0].max())
        rms_now = float(np.sqrt(np.mean(recent[:, 1] ** 2)))
        peak_hold = float(arr[-self.hold_blocks:, 0].max())
        raw_hold = float(arr[-self.hold_blocks:, 2].max())
        # room noise: quietest 300 ms in the last 20 s (sliding mean power via cumulative sums)
        k = min(30, len(arr))
        p2 = np.concatenate([[0.0], np.cumsum(arr[:, 1] ** 2)])
        quiet = float(np.sqrt(np.min(p2[k:] - p2[:-k]) / k))
        return {
            "rms_db": db(rms_now), "peak_db": db(peak_now), "peak_hold_db": db(peak_hold), "noise_db": db(quiet),
            "clipping": raw_hold >= 0.999, "silence_s": self.zero_frames / self.sr, "overflows": self.overflows,
            "mode": self.mode,
        }

    def heard_anything(self):
        """True if anything above digital silence arrived in the last keep_s seconds."""
        return any(float(np.max(np.abs(b))) > SILENCE_LIN for b in snapshot(self.ring) if len(b))

    def save_ring(self, path):
        blocks = snapshot(self.ring)
        if not blocks:
            return 0.0
        w = WavWriter(path, self.sr)
        w.write(np.concatenate(blocks))
        secs = w.seconds
        w.close()
        return secs


def db(x):
    return 20.0 * np.log10(max(float(x), 1e-10))


def snapshot(dq):
    """Copy a deque that the audio thread may be appending to."""
    for _ in range(5):
        try:
            return list(dq)
        except RuntimeError:     # "deque mutated during iteration"
            time.sleep(0.001)
    return []
