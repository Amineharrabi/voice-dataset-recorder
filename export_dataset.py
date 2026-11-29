"""Assemble the cut sessions into one training dataset (LJSpeech-style layout).

For every line, the newest clip across all sessions wins (later session, then later take). Clips with flags are
left out unless their flags are listed in --allow (e.g. --allow text_check hot_peak); `no_speech` clips never have
a file. Run cut_session.py on every session first.

Output:
  <out>/wavs/<line id>.wav     mono 16-bit PCM, resampled to --sr (default 24000), high-passed at --highpass Hz
                               (default 80: removes mains hum, keeps the voice; 0 = off)
  <out>/metadata.csv           <line id>|<transcript>|<transcript>   (LJSpeech format: id|text|normalized text)
  <out>/manifest.csv           id, session, take, duration, source clip, flags, Whisper text and WER
  <out>/excluded.csv           lines that were left out, and why

Usage:
  python export_dataset.py                               (sessions in ./voice, or "out" in local_settings.json)
  python export_dataset.py --sessions D:/voice-data --out dataset --sr 22050 --allow text_check
  python export_dataset.py --holdout session_03          (that session goes to <out>/holdout/ instead)
"""
import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def default_sessions_root():
    s = os.path.join(HERE, "local_settings.json")
    out = json.load(open(s, encoding="utf-8")).get("out") if os.path.exists(s) else None
    return os.path.join(out or os.path.join(HERE, "voice"), "sessions")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", default=None, help="folder with session_NN subfolders (default: <voice>/sessions)")
    ap.add_argument("--out", default=os.path.join(HERE, "dataset"))
    ap.add_argument("--sr", type=int, default=24000, help="output sample rate (0 = keep the recording's rate)")
    ap.add_argument("--highpass", type=float, default=80.0, help="high-pass cutoff in Hz (0 = off)")
    ap.add_argument("--allow", nargs="*", default=[], help="flags that don't exclude a clip")
    ap.add_argument("--holdout", nargs="*", default=[], help="session names exported to <out>/holdout instead")
    args = ap.parse_args(argv)

    root = args.sessions or default_sessions_root()
    if not os.path.isdir(root):
        sys.exit(f"No sessions folder: {root}")
    sessions = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "cut", "report.csv")))
    if not sessions:
        sys.exit(f"No cut sessions in {root} (run cut_session.py on each session first)")
    missing = sorted(d for d in os.listdir(root) if d.startswith("session_") and d not in sessions)
    if missing:
        print("Not cut yet (skipped): " + ", ".join(missing))

    best = {}                     # item_id -> row (newest wins: sessions are sorted, report rows are in time order)
    for s in sessions:
        with open(os.path.join(root, s, "cut", "report.csv"), encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                r["session"] = s
                best[r["item_id"]] = r

    allowed = set(args.allow)
    keep, excluded = [], []
    for iid, r in best.items():
        flags = set(r.get("flags", "").split())
        if not r.get("file"):
            excluded.append((iid, r["session"], "no clip (" + (r.get("flags") or "no speech") + ")"))
        elif flags - allowed:
            excluded.append((iid, r["session"], "flags: " + " ".join(sorted(flags - allowed))))
        else:
            keep.append(r)

    if os.path.exists(args.out) and os.listdir(args.out):
        sys.exit(f"{args.out} exists and isn't empty; choose another --out (nothing was overwritten)")
    af = [f"highpass=f={args.highpass}:poles=2"] if args.highpass > 0 else []
    totals = {}
    for part in ("train", "holdout"):
        rows = [r for r in keep if (r["session"] in args.holdout) == (part == "holdout")]
        if not rows:
            continue
        base = args.out if part == "train" else os.path.join(args.out, "holdout")
        os.makedirs(os.path.join(base, "wavs"), exist_ok=True)
        with open(os.path.join(base, "metadata.csv"), "w", encoding="utf-8", newline="") as meta, \
                open(os.path.join(base, "manifest.csv"), "w", encoding="utf-8", newline="") as man:
            mw = csv.writer(man)
            mw.writerow(["id", "session", "take", "duration_s", "source", "flags", "transcript", "whisper", "wer"])
            dur = 0.0
            for r in sorted(rows, key=lambda r: r["item_id"]):
                src = os.path.join(root, r["session"], "cut", "clips", r["file"])
                dst = os.path.join(base, "wavs", r["item_id"] + ".wav")
                cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", src, "-ac", "1", "-c:a", "pcm_s16le"]
                if af:
                    cmd += ["-af", ",".join(af)]
                if args.sr:
                    cmd += ["-ar", str(args.sr)]
                subprocess.run(cmd + [dst], check=True)
                text = r["expected"].replace("|", " ").strip()
                meta.write(f"{r['item_id']}|{text}|{text}\n")
                d = float(r.get("clip_s") or 0)
                dur += d
                mw.writerow([r["item_id"], r["session"], r["take"], d, os.path.relpath(src, args.out),
                             r.get("flags", ""), text, r.get("heard", ""), r.get("wer", "")])
        totals[part] = (len(rows), dur)

    with open(os.path.join(args.out, "excluded.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "session", "reason"])
        w.writerows(sorted(excluded))
    for part, (n, d) in totals.items():
        print(f"{part}: {n} clips, {d / 60:.1f} min")
    print(f"excluded: {len(excluded)} lines (see excluded.csv)   from {len(sessions)} session(s)\nWrote {args.out}")


if __name__ == "__main__":
    main()
