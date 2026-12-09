"""Count how often the reference breaks pyannote 3.1 segmentation limits.

Limits: at most 3 speakers per 10 s window, at most 2 speaking at once.
Reads reference RTTM files only (no pyannote import).
Usage: python count_limits.py data/ava-avd-test/rttm/test
"""
import glob
import os
import sys
from collections import defaultdict

import numpy as np

RES = 0.01          # 10 ms frames
WIN, STEP = 10.0, 1.0

ref_dir = sys.argv[1]
n_win = n_win4 = 0
speech = over2 = over3 = 0.0
for path in sorted(glob.glob(os.path.join(ref_dir, "*.rttm"))):
    segs = defaultdict(list)
    for line in open(path):
        p = line.split()
        if p and p[0] == "SPEAKER":
            s, d = float(p[3]), float(p[4])
            segs[p[7]].append((s, s + d))
    end = max(e for v in segs.values() for _, e in v)
    n = int(np.ceil(end / RES)) + 1
    act = np.zeros((len(segs), n), dtype=bool)
    for i, v in enumerate(segs.values()):
        for s, e in v:
            act[i, int(s / RES):int(e / RES)] = True
    cnt = act.sum(0)
    speech += (cnt > 0).sum() * RES
    over2 += (cnt >= 2).sum() * RES
    over3 += (cnt >= 3).sum() * RES
    w, st = int(WIN / RES), int(STEP / RES)
    for t in range(0, max(1, n - w + 1), st):
        k = int(act[:, t:t + w].any(1).sum())
        if k > 0:
            n_win += 1
            n_win4 += k >= 4

print(f"speech time            : {speech:8.1f} s")
print(f"2+ speaking at once    : {100 * over2 / speech:5.2f} % of speech time")
print(f"3+ speaking at once    : {100 * over3 / speech:5.2f} % of speech time  (pyannote max is 2)")
print(f"10 s windows with 4+   : {100 * n_win4 / n_win:5.2f} % of {n_win} windows  (pyannote max is 3)")
