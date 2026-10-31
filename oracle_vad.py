"""Oracle VAD post-processing for pyannote outputs.

Reference speech regions replace pyannote's speech detection:
- hypothesis speech outside reference speech is removed,
- reference speech that pyannote missed is assigned to the closest hypothesis
  speaker by embedding cosine similarity (temporally nearest speaker for
  regions shorter than --min_embed_s).
Speaker labels inside detected speech are left untouched.
"""
import argparse
import wave
from pathlib import Path

import numpy as np
import torch
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm

p = argparse.ArgumentParser()
p.add_argument("--hyp_dir", required=True)
p.add_argument("--out_dir", required=True)
p.add_argument("--embed_model", required=True)
p.add_argument("--ref_dir", default="data/ava-avd-test/rttm/test")
p.add_argument("--audio_dir", default="data/ava-avd-test/audio/test")
p.add_argument("--min_embed_s", type=float, default=0.5)
p.add_argument("--max_chunk_s", type=float, default=10.0)
args = p.parse_args()

SR = 16000
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pipe = Pipeline.from_pretrained(args.embed_model)
pipe.to(device)
emb_model = pipe._embedding
print("device:", device, "| embedding:", type(emb_model).__name__, flush=True)


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return x.astype(np.float32) / 32768.0


def embed(x, seg):
    a, b = int(seg.start * SR), int(seg.end * SR)
    w = torch.from_numpy(x[a:b].copy())[None, None].to(device)
    with torch.inference_mode():
        e = np.asarray(emb_model(w))[0]
    if not np.all(np.isfinite(e)):
        return None
    return e / (np.linalg.norm(e) + 1e-9)


def seg_distance(s, g):
    return max(0.0, s.start - g.end, g.start - s.end)


out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
tot_fa = tot_gap = 0.0
tot_emb = tot_time = 0

for hyp_path in sorted(Path(args.hyp_dir).glob("*.rttm")):
    clip = hyp_path.stem
    ref = next(iter(load_rttm(str(Path(args.ref_dir) / hyp_path.name)).values()))
    hyp_all = load_rttm(str(hyp_path))
    hyp = next(iter(hyp_all.values())) if hyp_all else Annotation(uri=clip)
    x = read_wav(Path(args.audio_dir) / f"{clip}.wav")

    ref_speech = ref.get_timeline().support()
    hyp_speech = hyp.get_timeline().support()

    # 1) drop hypothesis speech outside reference speech
    new = hyp.crop(ref_speech, mode="intersection")
    fa_removed = hyp_speech.duration() - new.get_timeline().support().duration()

    # 2) speaker centroids from non-overlapped hypothesis speech
    overlap = hyp.get_overlap()
    cents = {}
    for spk in hyp.labels():
        vecs, ws = [], []
        for seg in hyp.label_timeline(spk).support().extrude(overlap):
            t = seg.start
            while t < seg.end - 1e-6:
                sub = Segment(t, min(seg.end, t + args.max_chunk_s))
                if sub.duration >= args.min_embed_s:
                    e = embed(x, sub)
                    if e is not None:
                        vecs.append(e)
                        ws.append(sub.duration)
                t += args.max_chunk_s
        if vecs:
            c = np.average(np.stack(vecs), axis=0, weights=ws)
            cents[spk] = c / (np.linalg.norm(c) + 1e-9)

    # 3) fill reference speech that pyannote missed
    gaps = ref_speech.extrude(hyp_speech)
    n_emb = n_time = 0
    for i, g in enumerate(gaps):
        label = None
        if cents and g.duration >= args.min_embed_s:
            e = embed(x, g)
            if e is not None:
                label = max(cents, key=lambda k: float(cents[k] @ e))
                n_emb += 1
        if label is None and len(hyp):
            label = min(hyp.itertracks(yield_label=True), key=lambda t: seg_distance(t[0], g))[2]
            n_time += 1
        if label is None:
            label = "SPEAKER_FILL"
        new[g, f"fill{i}"] = label

    new.uri = clip
    with open(out / f"{clip}.rttm", "w") as f:
        new.write_rttm(f)
    tot_fa += fa_removed
    tot_gap += gaps.duration()
    tot_emb += n_emb
    tot_time += n_time
    print(f"{clip}: FA silinen {fa_removed:6.1f} s | doldurulan {gaps.duration():6.1f} s "
          f"({n_emb} embedding, {n_time} zaman)", flush=True)

print(f"\nTOPLAM: FA silinen {tot_fa:.1f} s | doldurulan {tot_gap:.1f} s | "
      f"{tot_emb} embedding ile, {tot_time} zamana gore")
