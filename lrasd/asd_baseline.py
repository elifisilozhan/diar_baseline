"""LR-ASD analysis and simple audio-visual baselines on the AVA-AVD test set.

For every clip that has LR-ASD output (results/<clip>/tracks.pckl, scores.pckl):
  1. Coverage: how much reference speech has a visible speaking face, which
     speakers are never seen speaking, how pure each speaking track is.
  2. Baselines, all scored with the same DER (collar 0, overlap included):
     - orig      : pyannote output as it is
     - grid      : pyannote output after the 10 ms grid round trip (sanity check)
     - vote      : inside each speaking face track, single-speaker frames get
                   the track's majority pyannote label (no reference used)
     - vote_fill : vote, plus silent pyannote frames inside a speaking track
                   get that label too (no reference used)
     - oracle    : inside speaking-face frames, the reference itself
                   (upper bound of what vision could fix; uses the reference)
Usage: python asd_baseline.py [--hyp_dir ...] [--thr 0] [--collar 0]
"""
import argparse
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

H0 = Path.home()
p = argparse.ArgumentParser()
p.add_argument("--asd_dir", default=str(H0 / "LR-ASD/results"))
p.add_argument("--ref_dir", default=str(H0 / "diar/data/ava-avd-test/rttm/test"))
p.add_argument("--hyp_dir", default=str(H0 / "diar/out/speaker-diarization-3.1_all"))
p.add_argument("--out_dir", default=str(H0 / "diar/out/asd_fusion"))
p.add_argument("--thr", type=float, default=0.0, help="LR-ASD score above this = speaking")
p.add_argument("--collar", type=float, default=0.0)
a = p.parse_args()
FPS, RES = 25.0, 0.01
SYSTEMS = ["orig", "grid", "vote", "vote_fill", "oracle"]


def load(path):
    if not Path(path).exists():
        return None
    d = load_rttm(str(path))
    return next(iter(d.values())) if d else Annotation()


def to_grid(ann, n):
    labels = sorted(ann.labels())
    M = np.zeros((n, len(labels)), dtype=bool)
    for seg, _, lab in ann.itertracks(yield_label=True):
        M[int(round(seg.start / RES)):int(round(seg.end / RES)), labels.index(lab)] = True
    return labels, M


def from_grid(labels, M, uri):
    ann = Annotation(uri=uri)
    for j, lab in enumerate(labels):
        d = np.diff(np.concatenate([[0], M[:, j].astype(np.int8), [0]]))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            ann[Segment(s * RES, e * RES), lab] = lab
    return ann


def asd_tracks(clip, n):
    d = Path(a.asd_dir) / clip
    tracks = pickle.load(open(d / "tracks.pckl", "rb"))
    scores = pickle.load(open(d / "scores.pckl", "rb"))
    out = []
    for t, s in zip(tracks, scores):
        f = np.asarray(t["track"]["frame"])
        s = np.asarray(s, dtype=float)
        k = min(len(f), len(s))
        m = np.zeros(n, dtype=bool)
        for fr in f[:k][s[:k] > a.thr]:
            i0, i1 = int(fr / FPS / RES), int((fr + 1) / FPS / RES)
            m[i0:min(i1, n)] = True
        if m.any():
            out.append(m)
    return out


metrics = {k: DiarizationErrorRate(collar=a.collar, skip_overlap=False) for k in SYSTEMS}
st = Counter()
spk_tot, spk_seen = {}, {}
done, missing = [], []
Path(a.out_dir, "vote").mkdir(parents=True, exist_ok=True)
Path(a.out_dir, "vote_fill").mkdir(parents=True, exist_ok=True)

for rp in sorted(Path(a.ref_dir).glob("*.rttm")):
    c = rp.stem
    if not (Path(a.asd_dir) / c / "scores.pckl").exists():
        missing.append(c)
        continue
    ref = load(rp)
    hyp = load(Path(a.hyp_dir) / rp.name)
    if hyp is None:
        print(f"pyannote cikti yok: {c}")
        missing.append(c)
        continue
    end = ref.get_timeline().extent().end
    if len(hyp):
        end = max(end, hyp.get_timeline().extent().end)
    n = int(end / RES) + 2
    rl, R = to_grid(ref, n)
    hl, H = to_grid(hyp, n)
    tracks = asd_tracks(c, n)
    S = np.zeros(n, dtype=bool)
    for m in tracks:
        S |= m
    speech = R.any(1)

    st["speech"] += speech.sum()
    st["seen"] += (speech & S).sum()
    st["S"] += S.sum()
    st["S_nospeech"] += (S & ~speech).sum()
    st["tracks"] += len(tracks)
    for j, lab in enumerate(rl):
        spk_tot[(c, lab)] = R[:, j].sum()
        spk_seen[(c, lab)] = (R[:, j] & S).sum()
    for m in tracks:
        if len(rl):
            st["pur_hit"] += R[m].sum(0).max()
        st["pur_all"] += m.sum()

    V, VF = H.copy(), H.copy()
    if len(hl):
        for m in tracks:
            votes = H[m].sum(0)
            if votes.max() == 0:
                continue
            L = int(votes.argmax())
            single = m & (H.sum(1) == 1)
            for M_ in (V, VF):
                M_[single] = False
                M_[single, L] = True
            VF[m & (H.sum(1) == 0), L] = True

    mapping = metrics["orig"].optimal_mapping(ref, hyp)
    inv = {r: h for h, r in mapping.items()}
    ol = list(hl) + [f"REF_{lab}" for lab in rl if lab not in inv]
    O = np.zeros((n, len(ol)), dtype=bool)
    O[:, :len(hl)] = H
    O[S] = False
    for j, lab in enumerate(rl):
        k = ol.index(inv[lab]) if lab in inv else ol.index(f"REF_{lab}")
        O[S & R[:, j], k] = True

    metrics["orig"](ref, hyp)
    for key, (lab, M_) in {"grid": (hl, H), "vote": (hl, V), "vote_fill": (hl, VF), "oracle": (ol, O)}.items():
        ann = from_grid(lab, M_, c)
        metrics[key](ref, ann)
        if key in ("vote", "vote_fill"):
            with open(Path(a.out_dir, key, f"{c}.rttm"), "w") as f:
                ann.write_rttm(f)
    done.append(c)

print(f"klip: {len(done)} islendi, {len(missing)} eksik" + (f" ({', '.join(missing[:5])}...)" if missing else ""))
if not done:
    raise SystemExit
sec = lambda x: x * RES
print("\n== Konusan yuz kapsami ==")
print(f"referans konusma           : {sec(st['speech']) / 60:7.1f} dk")
print(f"konusan yuz gorunen konusma: {100 * st['seen'] / st['speech']:6.1f} %")
never = [k for k in spk_tot if spk_tot[k] > 0 and spk_seen[k] == 0]
print(f"hic konusurken gorulmeyen  : {len(never)} / {len(spk_tot)} konusmaci "
      f"({100 * sum(spk_tot[k] for k in never) / st['speech']:.1f} % konusma)")
print(f"ASD 'konusuyor' ama referansta konusma yok: {100 * st['S_nospeech'] / max(st['S'], 1):.1f} % "
      f"of {sec(st['S']) / 60:.1f} dk")
print(f"iz safligi (izin cogunluk konusmacisi)   : {100 * st['pur_hit'] / max(st['pur_all'], 1):.1f} %  "
      f"({st['tracks']} konusan iz)")

print(f"\n== DER (collar={a.collar}, overlap dahil, %) ==")
print(f"{'sistem':10s} {'DER':>6s} {'FA':>6s} {'missed':>7s} {'conf':>6s}")
for k in SYSTEMS:
    acc = metrics[k].accumulated_
    tot = acc["total"]
    print(f"{k:10s} {100 * abs(metrics[k]):6.2f} {100 * acc['false alarm'] / tot:6.2f} "
          f"{100 * acc['missed detection'] / tot:7.2f} {100 * acc['confusion'] / tot:6.2f}")
