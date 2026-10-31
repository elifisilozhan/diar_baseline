"""Find where each AVA-AVD clip starts in the original movie (clip offset).

The clip audio (HF copy, 16 kHz mono) is searched inside the movie audio with
cross-correlation. Each clip is aligned twice, with its first and its last
30 s, so that drift (sample-rate or speed mismatch) shows up as a difference
between the two offsets. A normalized correlation close to 1.0 means the two
audio signals are the same samples.

Usage:
    python align_offsets.py --video videos/4ZpjKfu6Cl8.mkv

Output: one line per clip on screen and offsets.tsv (appended) in the
working directory.
"""
import argparse
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import correlate

SR = 16000
EXPECTED = {"c_01": 900.0, "c_02": 1200.0, "c_03": 1500.0}  # AVA: 15th, 20th, 25th min

p = argparse.ArgumentParser()
p.add_argument("--video", required=True)
p.add_argument("--clips_dir", default="data/ava-avd-test/audio/test")
p.add_argument("--template_s", type=float, default=30.0)
p.add_argument("--search_before_s", type=float, default=10.0)
p.add_argument("--search_after_s", type=float, default=60.0)
p.add_argument("--out", default="offsets.tsv")
args = p.parse_args()

film = Path(args.video).stem


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1, path
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return x.astype(np.float32) / 32768.0


# Movie audio from the very start (no seeking, so sample 0 = film time 0),
# converted exactly like the official preprocessing (mono, 16 kHz).
movie_wav = Path(args.video).with_suffix(".16k.wav")
if not movie_wav.exists():
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", args.video, "-t", "1900",
         "-vn", "-ac", "1", "-ar", str(SR), str(movie_wav)],
        check=True,
    )
movie = read_wav(movie_wav)


def locate(template, approx_start):
    """Return (best start in s, normalized correlation) near approx_start."""
    lo = max(0, int((approx_start - args.search_before_s) * SR))
    hi = min(len(movie), int((approx_start + args.search_after_s) * SR) + len(template))
    region = movie[lo:hi]
    c = correlate(region, template, mode="valid", method="fft")
    # local energy of the region under the template, for normalization
    cs = np.concatenate([[0.0], np.cumsum(region.astype(np.float64) ** 2)])
    e = np.sqrt(np.maximum(cs[len(template):] - cs[:-len(template)], 0.0))
    ncc = c / (e * np.linalg.norm(template) + 1e-9)
    k = int(np.argmax(ncc))
    return (lo + k) / SR, float(ncc[k])


new_file = not Path(args.out).exists() or Path(args.out).stat().st_size == 0
with open(args.out, "a") as f:
    if new_file:
        f.write("clip\toffset_s\toffset_end_s\tdrift_ms\tncc_start\tncc_end\tclip_dur_s\n")
    print(f"{'klip':20s} {'offset':>10s} {'offset_son':>10s} {'kayma_ms':>9s} {'ncc_bas':>8s} {'ncc_son':>8s}")
    for clip_path in sorted(Path(args.clips_dir).glob(f"{film}_c_*.wav")):
        clip = read_wav(clip_path)
        dur = len(clip) / SR
        n = int(args.template_s * SR)
        exp = EXPECTED[clip_path.stem[-4:]]

        off, ncc_a = locate(clip[:n], exp)
        end_pos, ncc_b = locate(clip[-n:], off + dur - args.template_s)
        off_end = end_pos - (dur - args.template_s)
        drift_ms = (off_end - off) * 1000

        print(f"{clip_path.stem:20s} {off:10.4f} {off_end:10.4f} {drift_ms:9.2f} {ncc_a:8.4f} {ncc_b:8.4f}")
        f.write(f"{clip_path.stem}\t{off:.6f}\t{off_end:.6f}\t{drift_ms:.3f}\t{ncc_a:.5f}\t{ncc_b:.5f}\t{dur:.4f}\n")

print(f"\nKaydedildi: {args.out}")
