"""Summarise LR-ASD output per face track and list the reference speech in the same window.

Usage: python asd_summary.py <video name> <film time of video start, s> <clip id> <clip offset, s>
"""
import pickle
import sys

import numpy as np

name, start, clip, offset = sys.argv[1], float(sys.argv[2]), sys.argv[3], float(sys.argv[4])
FPS = 25.0
fmt = lambda t: f"{int(t // 60):02d}:{t % 60:04.1f}"

tracks = pickle.load(open(f"demo/{name}/pywork/tracks.pckl", "rb"))
scores = pickle.load(open(f"demo/{name}/pywork/scores.pckl", "rb"))
print(f"== LR-ASD face tracks in {name} (video time / film time) ==")
for i, (t, s) in enumerate(zip(tracks, scores)):
    frames = np.asarray(t["track"]["frame"])
    s = np.asarray(s, dtype=float)
    a, b = frames[0] / FPS, frames[-1] / FPS
    print(f"track {i:2d}  {a:5.1f}-{b:5.1f}s  film {fmt(start + a)}-{fmt(start + b)}  "
          f"speaking {100 * (s > 0).mean():5.1f}% of frames  mean score {s.mean():+.2f}")

print(f"\n== Reference speech in the same window ({clip}) ==")
lo, hi = start - offset, start - offset + 60
for line in open(f"{sys.path[0]}/../diar/data/ava-avd-test/rttm/test/{clip}.rttm"):
    p = line.split()
    s0, d, spk = float(p[3]), float(p[4]), p[7]
    if s0 + d > lo and s0 < hi:
        print(f"{spk}  video {s0 - lo:5.1f}-{s0 + d - lo:5.1f}s  film {fmt(offset + s0)}-{fmt(offset + s0 + d)}")
