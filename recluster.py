"""Replay the clustering step of a pyannote pipeline from cached features.

Reads the npz files written by cache_features.py, runs clustering with the
given hyper-parameters, rebuilds the diarization exactly like
SpeakerDiarization.apply() and writes one RTTM per clip. No model inference.
"""
import argparse
from pathlib import Path

import numpy as np
from pyannote.audio import Pipeline
from pyannote.core import SlidingWindow, SlidingWindowFeature

p = argparse.ArgumentParser()
p.add_argument("--cache_dir", required=True)
p.add_argument("--out_dir", required=True)
p.add_argument("--model", default="pyannote/speaker-diarization-3.1")
p.add_argument("--threshold", type=float)
p.add_argument("--min_cluster_size", type=int)
p.add_argument("--method")
p.add_argument("--constrained", action="store_true")
args = p.parse_args()

pipe = Pipeline.from_pretrained(args.model)
params = pipe.parameters(instantiated=True)
for key in ("threshold", "min_cluster_size", "method"):
    value = getattr(args, key)
    if value is not None:
        params["clustering"][key] = value
pipe.instantiate(params)
pipe.clustering.constrained_assignment = args.constrained
print("clustering:", params["clustering"], "constrained:", args.constrained, flush=True)


def swf(data, sw):
    return SlidingWindowFeature(data, SlidingWindow(start=sw[0], duration=sw[1], step=sw[2]))


out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
n_spk = []
for npz in sorted(Path(args.cache_dir).glob("*.npz")):
    z = np.load(npz)
    seg = swf(z["seg"], z["seg_sw"])
    count = pipe.speaker_count(seg, pipe._segmentation.model.receptive_field, warm_up=(0.0, 0.0))
    emb = z["emb"]

    hard, _, _ = pipe.clustering(embeddings=emb, segmentations=seg,
                                 num_clusters=None, min_clusters=1, max_clusters=np.inf)
    n_spk.append(int(np.max(hard)) + 1)

    inactive = np.sum(seg.data, axis=1) == 0
    hard[inactive] = -2
    discrete = pipe.reconstruct(seg, hard, count)
    diar = pipe.to_annotation(discrete, min_duration_on=0.0,
                              min_duration_off=pipe.segmentation.min_duration_off)
    diar.uri = npz.stem
    with open(out / f"{npz.stem}.rttm", "w") as f:
        diar.write_rttm(f)

print(f"{len(n_spk)} clips, mean predicted speakers {np.mean(n_spk):.2f}", flush=True)
