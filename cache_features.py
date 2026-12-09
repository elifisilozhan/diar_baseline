"""Run a pyannote pipeline once and cache the inputs of its clustering step.

For every WAV, saves (npz): segmentation scores, frame-level speaker count and
chunk-level speaker embeddings, plus the sliding windows needed to rebuild
them. These do not depend on clustering hyper-parameters, so clustering
experiments can later be replayed on CPU without re-running the models.
The normal pipeline output is also written as RTTM for a sanity check.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from pyannote.audio import Pipeline

p = argparse.ArgumentParser()
p.add_argument("--audio_dir", required=True)
p.add_argument("--out_dir", required=True)
p.add_argument("--model", default="pyannote/speaker-diarization-3.1")
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pipe = Pipeline.from_pretrained(args.model)
pipe.to(device)
print("device:", device, "| params:", pipe.parameters(instantiated=True), flush=True)

out = Path(args.out_dir)
(out / "rttm").mkdir(parents=True, exist_ok=True)


def sw(x):
    s = x.sliding_window
    return np.array([s.start, s.duration, s.step], dtype=np.float64)


for wav in sorted(Path(args.audio_dir).glob("*.wav")):
    store = {}

    def hook(name, artefact, file=None, total=None, completed=None, **kwargs):
        if completed is None and name in ("segmentation", "speaker_counting", "embeddings"):
            store[name] = copy.deepcopy(artefact)

    res = pipe({"audio": str(wav), "uri": wav.stem}, hook=hook)
    diar = getattr(res, "speaker_diarization", res)
    with open(out / "rttm" / f"{wav.stem}.rttm", "w") as f:
        diar.write_rttm(f)

    seg, cnt, emb = store["segmentation"], store["speaker_counting"], store["embeddings"]
    np.savez_compressed(
        out / f"{wav.stem}.npz",
        seg=seg.data.astype(np.float32), seg_sw=sw(seg),
        cnt=cnt.data, cnt_sw=sw(cnt),
        emb=np.asarray(emb, dtype=np.float32),
    )
    print(f"{wav.stem}: seg {seg.data.shape} emb {np.asarray(emb).shape}", flush=True)
