"""Visual-only speaker diarization baseline (like V-AHC in Pan et al.).

Speaking face tracks (LR-ASD score > --thr) are clustered by face identity
(FaceNet track embeddings from face_embed.py, AHC, cosine distance).  Each face
cluster is one speaker, active wherever one of its tracks is speaking.
Scored with the same DER as the audio systems, for several clustering thresholds.
Usage: python visual_diar.py [--thresholds 0.3,0.4,0.5,0.6,0.7] [--collar 0]
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate
from scipy.cluster.hierarchy import fcluster, linkage

H0 = Path.home()
p = argparse.ArgumentParser()
p.add_argument("--asd_dir", default=str(H0 / "LR-ASD/results"))
p.add_argument("--emb_dir", default=str(H0 / "LR-ASD/face_emb"))
p.add_argument("--ref_dir", default=str(H0 / "diar/data/ava-avd-test/rttm/test"))
p.add_argument("--out_dir", default=str(H0 / "diar/out/visual_only"))
p.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7")
p.add_argument("--method", default="average")
p.add_argument("--thr", type=float, default=0.0, help="LR-ASD speaking threshold")
p.add_argument("--min_frames", type=int, default=5, help="min speaking frames for a track")
p.add_argument("--collar", type=float, default=0.0)
a = p.parse_args()
FPS = 25.0
TH = [float(x) for x in a.thresholds.split(",")]


def speaking_runs(frames, s):
    """Contiguous speaking frame runs -> list of (start s, end s)."""
    f = frames[s > a.thr]
    if len(f) == 0:
        return []
    cut = np.where(np.diff(f) > 1)[0]
    starts = np.r_[f[0], f[cut + 1]]
    ends = np.r_[f[cut], f[-1]] + 1
    return [(b / FPS, e / FPS) for b, e in zip(starts, ends)]


metrics = {t: DiarizationErrorRate(collar=a.collar, skip_overlap=False) for t in TH}
nspk = {t: [] for t in TH}
nref = []
for t in TH:
    Path(a.out_dir, f"t{t:.2f}").mkdir(parents=True, exist_ok=True)

clips = sorted(r.stem for r in Path(a.ref_dir).glob("*.rttm"))
done = 0
for c in clips:
    npz = Path(a.emb_dir) / f"{c}.npz"
    if not npz.exists():
        print(f"gomme yok: {c}")
        continue
    ref = next(iter(load_rttm(str(Path(a.ref_dir) / f"{c}.rttm")).values()))
    nref.append(len(ref.labels()))
    tracks = pickle.load(open(Path(a.asd_dir) / c / "tracks.pckl", "rb"))
    scores = pickle.load(open(Path(a.asd_dir) / c / "scores.pckl", "rb"))
    E = np.load(npz)
    ids, runs = [], []
    for i, (t, s) in enumerate(zip(tracks, scores)):
        f = np.asarray(t["track"]["frame"])
        s = np.asarray(s, dtype=float)
        k = min(len(f), len(s))
        if (s[:k] > a.thr).sum() < a.min_frames or not E["valid"][i]:
            continue
        ids.append(i)
        runs.append(speaking_runs(f[:k], s[:k]))
    X = E["emb"][ids]
    for th in TH:
        if len(ids) == 0:
            lab = np.zeros(0, dtype=int)
        elif len(ids) == 1:
            lab = np.array([1])
        else:
            lab = fcluster(linkage(X, method=a.method, metric="cosine"), th, criterion="distance")
        hyp = Annotation(uri=c)
        for r, l in zip(runs, lab):
            for b, e in r:
                hyp[Segment(b, e)] = f"F{l}"
        hyp = hyp.support()  # merge overlapping segments of the same face cluster
        nspk[th].append(len(set(lab)))
        metrics[th](ref, hyp)
        with open(Path(a.out_dir, f"t{th:.2f}", f"{c}.rttm"), "w") as fh:
            hyp.write_rttm(fh)
    done += 1

print(f"klip: {done}   referans kisi/klip: {np.mean(nref):.2f}")
print(f"\n== Sadece goruntu DER (collar={a.collar}, overlap dahil, %) ==")
print(f"{'esik':>5s} {'DER':>6s} {'FA':>6s} {'missed':>7s} {'conf':>6s} {'kisi/klip':>9s}")
for th in TH:
    acc = metrics[th].accumulated_
    tot = acc["total"]
    print(f"{th:5.2f} {100 * abs(metrics[th]):6.2f} {100 * acc['false alarm'] / tot:6.2f} "
          f"{100 * acc['missed detection'] / tot:7.2f} {100 * acc['confusion'] / tot:6.2f} "
          f"{np.mean(nspk[th]):9.2f}")
