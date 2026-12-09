"""Paired bootstrap over clips: is the DER difference between two systems real?

Resamples clips with replacement and recomputes the total DER of both systems
on the same resampled set, so the clip difficulty is paired.
"""
import argparse
import glob
import os

import numpy as np
from pyannote.core import Annotation
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

p = argparse.ArgumentParser()
p.add_argument("--ref_dir", default="data/ava-avd-test/rttm/test")
p.add_argument("--a", required=True, help="baseline RTTM folder")
p.add_argument("--b", required=True, help="new system RTTM folder")
p.add_argument("--collar", type=float, default=0.0)
p.add_argument("--n", type=int, default=10000)
args = p.parse_args()

metric = DiarizationErrorRate(collar=args.collar, skip_overlap=False)


def load(path):
    if not os.path.exists(path):
        return Annotation()
    return next(iter(load_rttm(path).values()), Annotation())


rows = []
for ref_path in sorted(glob.glob(os.path.join(args.ref_dir, "*.rttm"))):
    uri = os.path.basename(ref_path)[:-5]
    ref = load(ref_path)
    errs = []
    for d in (args.a, args.b):
        c = metric(ref, load(os.path.join(d, uri + ".rttm")), detailed=True)
        errs.append(c["false alarm"] + c["missed detection"] + c["confusion"])
    rows.append((errs[0], errs[1], c["total"]))
E = np.array(rows)
n = len(E)


def der(idx):
    tot = E[idx, 2].sum()
    return 100 * E[idx, 0].sum() / tot, 100 * E[idx, 1].sum() / tot


a, b = der(np.arange(n))
rng = np.random.default_rng(0)
diffs = np.array([np.subtract(*der(rng.integers(0, n, n))[::-1]) for _ in range(args.n)])
lo, hi = np.percentile(diffs, [2.5, 97.5])
per_clip = (E[:, 1] - E[:, 0]) / E[:, 2]
print(f"clips: {n}   collar: {args.collar}")
print(f"DER a: {a:.2f}   DER b: {b:.2f}   difference b-a: {b - a:+.2f}")
print(f"95% bootstrap interval of the difference: [{lo:+.2f}, {hi:+.2f}]")
print(f"share of resamples where b is better: {100 * (diffs < 0).mean():.1f}%")
print(f"clips better / worse / equal with b: {(per_clip < -1e-9).sum()} / {(per_clip > 1e-9).sum()} / {(abs(per_clip) <= 1e-9).sum()}")
