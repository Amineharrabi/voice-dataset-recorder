"""Build reading/reading_order.tsv: every line to record, in the order the prompter shows them.

Sources (in reading/):
  source/cmuarctic.data   CMU ARCTIC prompts (unmodified; licence in source/LICENSE-CMU-ARCTIC.txt)
  coverage_original.txt   original coverage sentences (shuffled with a fixed seed)
  hard_cases.txt          numbers, money, acronyms, names... with optional "|| say:" / "|| note:" parts
  my_texts/*.txt          your own paragraphs, in your own style (one sentence per line, paragraphs separated by
                          a blank line, each starting with a "## title" line). Files whose name starts with
                          "example" are ignored. This folder is not committed to git (your texts stay private).

The sets are interleaved evenly, so every session gets a similar mix and the energy doesn't drop into hours of
ARCTIC at the end. A paragraph counts as one unit and is never split.

Columns of reading_order.tsv:
  idx         position in the reading order (0-based)
  item_id     stable ID (arctic_a0001, own_c0001, own_h001, <file stem>_05_03 for my_texts)
  set         arctic | coverage | own | hard
  group       paragraph ID for my_texts lines, else the item_id
  pos, glen   position of the line inside its group, and the group length
  text        what's shown on screen
  say         exact spoken form when it differs from text (numbers, symbols), else empty
  note        reading hint shown on screen (pronunciation, stress), else empty
  transcript  say if present, else text (the starting point for the training transcript)
  words       word count of the transcript

IDs come from positions in the files: once recording has started, only append new lines/paragraphs at the end of
a file (fixing typos in place is fine).

Usage:  python build_reading_order.py      (the prompter also runs it automatically when a text has changed)
"""
import csv
import glob
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
READING = os.path.join(HERE, "reading")
OUT_PATH = os.path.join(READING, "reading_order.tsv")
SEED = 4
WORDS_PER_SEC = 2.6        # ~155 words per minute; estimate only
STUDIO_FACTOR = 2.5        # time at the mic / clean speech time; estimate only
SESSION_MIN = 45


def sources():
    """Every file the reading order depends on (for the prompter's staleness check)."""
    return ([os.path.join(READING, "source", "cmuarctic.data"), os.path.join(READING, "coverage_original.txt"),
             os.path.join(READING, "hard_cases.txt"), os.path.abspath(__file__)] + own_text_files())


def own_text_files():
    return sorted(p for p in glob.glob(os.path.join(READING, "my_texts", "*.txt"))
                  if not os.path.basename(p).lower().startswith("example"))


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip("\n").rstrip("\r") for ln in f]


def split_hints(line):
    """'text || say: x || note: y' -> (text, say, note)."""
    parts = [p.strip() for p in line.split("||")]
    text, say, note = parts[0], "", ""
    for p in parts[1:]:
        if p.lower().startswith("say:"):
            say = p[4:].strip()
        elif p.lower().startswith("note:"):
            note = p[5:].strip()
        else:
            sys.exit(f"Unknown hint part {p!r} in line: {line}")
    return text, say, note


def item(item_id, set_name, text, say="", note="", group=None, pos=0, glen=1):
    for field in (text, say, note):
        if "\t" in field:
            sys.exit(f"Tab character in {item_id}")
    transcript = say or text
    return {
        "item_id": item_id, "set": set_name, "group": group or item_id, "pos": pos, "glen": glen,
        "text": text, "say": say, "note": note, "transcript": transcript,
        "words": len(re.findall(r"[A-Za-z0-9']+", transcript)),
    }


def load_arctic():
    path = os.path.join(READING, "source", "cmuarctic.data")
    pat = re.compile(r'^\(\s*(arctic_[ab]\d{4})\s+"(.*)"\s*\)\s*$')
    units = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            m = pat.match(ln)
            if not m:
                sys.exit(f"Unparsed ARCTIC line: {ln}")
            units.append([item(m.group(1), "arctic", m.group(2))])
    return units


def load_simple(name, prefix, width, set_name, shuffle):
    lines = [ln.strip() for ln in read_lines(os.path.join(READING, name))]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    units = [[item(f"{prefix}{i + 1:0{width}d}", set_name, *split_hints(ln))] for i, ln in enumerate(lines)]
    if shuffle:
        random.Random(SEED).shuffle(units)
    return units


def load_own():
    units = []
    for path in own_text_files():
        stem = re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(os.path.basename(path))[0]).strip("_").lower()
        blocks, block = [], []
        for ln in read_lines(path) + [""]:
            s = ln.strip()
            if s.startswith("#") and not s.startswith("##"):
                continue
            if not s:
                if block:
                    blocks.append(block)
                block = []
                continue
            block.append(s)
        for p, blk in enumerate(blocks, start=1):
            if not blk[0].startswith("## "):
                sys.exit(f"{os.path.basename(path)}: paragraph {p} has no '## title' line: {blk[0]}")
            sentences = blk[1:]
            gid = f"{stem}_{p:02d}"
            units.append([item(f"{gid}_{s_i:02d}", "own", *split_hints(s), group=gid, pos=s_i - 1,
                               glen=len(sentences)) for s_i, s in enumerate(sentences, start=1)])
    return units


def interleave(sets):
    """Evenly spread units of every set: always take from the set that is furthest behind."""
    sets = {k: v for k, v in sets.items() if v}
    taken = {k: 0 for k in sets}
    out = []
    for _ in range(sum(len(v) for v in sets.values())):
        k = min((k for k in sets if taken[k] < len(sets[k])),
                key=lambda k: ((taken[k] + 0.5) / len(sets[k]), list(sets).index(k)))
        out.append(sets[k][taken[k]])
        taken[k] += 1
    return out


def main(quiet=False):
    sets = {
        "arctic": load_arctic(),
        "coverage": load_simple("coverage_original.txt", "own_c", 4, "coverage", shuffle=True),
        "own": load_own(),
        "hard": load_simple("hard_cases.txt", "own_h", 3, "hard", shuffle=False),
    }
    order = [it for unit in interleave(sets) for it in unit]
    ids = [it["item_id"] for it in order]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        sys.exit(f"Duplicate IDs: {sorted(dupes)[:5]}")

    cols = ["idx", "item_id", "set", "group", "pos", "glen", "text", "say", "note", "transcript", "words"]
    with open(OUT_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\",
                           lineterminator="\n")
        w.writeheader()
        for i, it in enumerate(order):
            w.writerow({"idx": i, **it})
    if quiet:
        return OUT_PATH

    print(f"Wrote {OUT_PATH}")
    print(f"{'set':<10} {'units':>6} {'lines':>6} {'words':>7} {'speech min':>11}")
    tot_lines = tot_words = 0
    for k, units in sets.items():
        lines = sum(len(u) for u in units)
        words = sum(it["words"] for u in units for it in u)
        tot_lines += lines
        tot_words += words
        print(f"{k:<10} {len(units):>6} {lines:>6} {words:>7} {words / WORDS_PER_SEC / 60:>11.1f}")
    speech_min = tot_words / WORDS_PER_SEC / 60
    mic_min = speech_min * STUDIO_FACTOR
    print(f"{'total':<10} {'':>6} {tot_lines:>6} {tot_words:>7} {speech_min:>11.1f}")
    print(f"Estimated time at the mic: {mic_min / 60:.1f} h, about {mic_min / SESSION_MIN:.0f} sessions of "
          f"{SESSION_MIN} min (estimates: {WORDS_PER_SEC} words/s, x{STUDIO_FACTOR} studio overhead).")
    if not sets["own"]:
        print("No texts of your own yet: add paragraphs in reading/my_texts/ (see example.txt) so the model also "
              "learns your natural delivery.")
    return OUT_PATH


if __name__ == "__main__":
    main()
