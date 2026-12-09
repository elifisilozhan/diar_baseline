"""Compare LR-ASD output with the reference speakers of one clip.

For each reference speaker: total speech, and how much of it overlaps a face
track that LR-ASD marks as speaking (score > 0). Also reports speaking-face time
with no reference speech at all.
Usage: python asd_vs_ref.py <clip id>   (expects clips/<clip id>/pywork)
"""
import pickle
import sys
from collections import defaultdict

import numpy as np

clip = sys.argv[1]
FPS, RES = 25.0, 0.04
tracks = pickle.load(open(f"clips/{clip}/pywork/tracks.pckl", "rb"))
scores = pickle.load(open(f"clips/{clip}/pywork/scores.pckl", "rb"))

ref = defaultdict(list)
for line in open(f"../diar/data/ava-avd-test/rttm/test/{clip}.rttm"):
    p = line.split()
    ref[p[7]].append((float(p[3]), float(p[3]) + float(p[4])))
end = max(e for v in ref.values() for _, e in v) + 1
n = int(end / RES) + 1

seen = np.zeros(n, dtype=bool)                      # some face is speaking
for t, s in zip(tracks, scores):
    frames = np.asarray(t["track"]["frame"])[: len(s)]
    s = np.asarray(s, dtype=float)[: len(frames)]
    idx = (frames[s > 0] / FPS / RES).astype(int)
    seen[idx[idx < n]] = True

any_ref = np.zeros(n, dtype=bool)
print(f"{clip}\n{'speaker':8s} {'speech s':>9s} {'seen speaking s':>16s} {'share':>6s}")
for spk in sorted(ref, key=lambda k: -sum(e - b for b, e in ref[k])):
    m = np.zeros(n, dtype=bool)
    for b, e in ref[spk]:
        m[int(b / RES):int(e / RES)] = True
    any_ref |= m
    tot, hit = m.sum() * RES, (m & seen).sum() * RES
    print(f"{spk:8s} {tot:9.1f} {hit:16.1f} {100 * hit / max(tot, 1e-9):5.0f}%")
print(f"speaking-face time with no reference speech: {(seen & ~any_ref).sum() * RES:.1f} s "
      f"of {seen.sum() * RES:.1f} s")
