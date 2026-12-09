"""Trace pyannote 3.1 AgglomerativeClustering stage by stage.

For every reference speaker, records at which clustering stage it is lost:
  in_seg     : matched to an active local speaker in at least one chunk
  in_train   : at least one embedding passes filter_embeddings (min_active_ratio)
  own_raw    : majority label of a cluster after cutting the dendrogram at threshold
  own_large  : majority label of a cluster that survives min_cluster_size
  own_output : majority label of a final output speaker (all embeddings assigned)
Chunk-local speakers are mapped to reference speakers with the same permutation
as pyannote's OracleClustering. Pipeline behaviour is unchanged.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.clustering import AgglomerativeClustering
from pyannote.audio.pipelines.utils import oracle_segmentation
from pyannote.audio.utils.permutation import permutate
from pyannote.database.util import load_rttm


class TracingAgglomerative(AgglomerativeClustering):
    def __call__(self, embeddings, segmentations=None, num_clusters=None,
                 min_clusters=None, max_clusters=None, file=None, frames=None, **kwargs):
        T = {}
        self._trace = T
        seg = segmentations.data
        C, F, S = seg.shape
        oseg = oracle_segmentation(file, segmentations.sliding_window, frames=frames).data
        n, Fm = min(C, oseg.shape[0]), min(F, oseg.shape[1])
        ref_of = -np.ones((C, S), dtype=int)
        for c in range(n):
            o, s = oseg[c, :Fm], seg[c, :Fm]
            _, (perm, *_) = permutate(o[np.newaxis], s)
            for j, i in enumerate(perm):
                if i is not None and o[:, j].sum() > 0 and s[:, i].sum() > 0:
                    ref_of[c, i] = j
        T["ref_of"] = ref_of
        T["active"] = seg.sum(axis=1) > 0
        _, ci, si = self.filter_embeddings(embeddings, segmentations=segmentations)
        T["train_ref"] = ref_of[ci, si]
        out = super().__call__(embeddings, segmentations=segmentations,
                               num_clusters=num_clusters, min_clusters=min_clusters,
                               max_clusters=max_clusters, **kwargs)
        T["hard"] = out[0]
        return out

    def cluster(self, embeddings, min_clusters=None, max_clusters=None, num_clusters=None):
        x = embeddings.copy()
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        if len(x) > 1:
            raw = fcluster(linkage(x, method=self.method, metric="euclidean"),
                           self.threshold, criterion="distance") - 1
        else:
            raw = np.zeros(1, dtype=int)
        self._trace["raw"] = raw
        self._trace["mcs"] = min(self.min_cluster_size, max(1, round(0.1 * len(x))))
        final = super().cluster(embeddings, min_clusters=min_clusters,
                                max_clusters=max_clusters, num_clusters=num_clusters)
        self._trace["final_train"] = final
        return final


def majority_owners(clusters, labels, keep=None):
    owners = set()
    for k in np.unique(clusters):
        if keep is not None and k not in keep:
            continue
        lab = labels[(clusters == k) & (labels >= 0)]
        if len(lab):
            owners.add(Counter(lab.tolist()).most_common(1)[0][0])
    return owners


p = argparse.ArgumentParser()
p.add_argument("--out_dir", default="analysis/trace_3.1")
p.add_argument("--audio_dir", default="data/ava-avd-test/audio/test")
p.add_argument("--ref_dir", default="data/ava-avd-test/rttm/test")
p.add_argument("--method", default=None)
p.add_argument("--threshold", type=float, default=None)
p.add_argument("--min_cluster_size", type=int, default=None)
args = p.parse_args()

pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
pipe.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
assert type(pipe.clustering) is AgglomerativeClustering
params = pipe.parameters(instantiated=True)
for k in ("method", "threshold", "min_cluster_size"):
    if getattr(args, k) is not None:
        params["clustering"][k] = getattr(args, k)
pipe.instantiate(params)
pipe.clustering.__class__ = TracingAgglomerative
print("params:", pipe.parameters(instantiated=True), flush=True)

out = Path(args.out_dir)
(out / "rttm").mkdir(parents=True, exist_ok=True)
spk_rows, clip_rows = [], []

for wav in sorted(Path(args.audio_dir).glob("*.wav")):
    clip = wav.stem
    ref = next(iter(load_rttm(str(Path(args.ref_dir) / f"{clip}.rttm")).values()))
    labels = ref.labels()
    res = pipe({"audio": str(wav), "uri": clip, "annotation": ref})
    diar = getattr(res, "speaker_diarization", res)
    with open(out / "rttm" / f"{clip}.rttm", "w") as f:
        diar.write_rttm(f)

    T = pipe.clustering._trace
    ref_of, active, train_ref = T["ref_of"], T["active"], T["train_ref"]
    raw, final_train, hard = T["raw"], T["final_train"], T["hard"]
    counts = Counter(raw.tolist())
    large = {k for k, v in counts.items() if v >= T["mcs"]}
    act = active & (ref_of >= 0)

    stages = {
        "in_seg": set(ref_of[act].tolist()),
        "in_train": set(train_ref[train_ref >= 0].tolist()),
        "own_raw": majority_owners(raw, train_ref),
        "own_large": majority_owners(raw, train_ref, keep=large),
        "own_output": majority_owners(hard[act], ref_of[act]),
    }
    for j, spk in enumerate(labels):
        row = dict(clip=clip, spk=spk, dur_s=round(ref.label_duration(spk), 2),
                   n_local=int((ref_of[act] == j).sum()), n_train=int((train_ref == j).sum()))
        row.update({k: j in v for k, v in stages.items()})
        spk_rows.append(row)
    crow = dict(clip=clip, ref_spk=len(labels), n_train=len(train_ref),
                raw_k=len(counts), large_k=len(large), final_k=int(final_train.max()) + 1,
                out_k=len(diar.labels()), mcs=T["mcs"])
    crow.update({k: len(v) for k, v in stages.items()})
    clip_rows.append(crow)
    print(" ".join(f"{k}={v}" for k, v in crow.items()), flush=True)

sp = pd.DataFrame(spk_rows)
cl = pd.DataFrame(clip_rows)
sp.to_csv(out / "per_speaker.csv", index=False)
cl.to_csv(out / "per_clip.csv", index=False)

order = ["in_seg", "in_train", "own_raw", "own_large", "own_output"]
print(f"\n=== HUNI (toplam {len(sp)} referans konusmaci) ===")
prev = len(sp)
for st in order:
    n = int(sp[st].sum())
    print(f"{st:11s} {n:4d}  (kayip {prev - n:3d})  | kalanlarin medyan konusma suresi {sp[sp[st]].dur_s.median():6.1f} s")
    prev = n
lost = sp[~sp.own_output]
print(f"\nCiktida kendi konusmacisi olmayan: {len(lost)} kisi, medyan sure {lost.dur_s.median():.1f} s, "
      f"toplam {lost.dur_s.sum():.0f} s konusma")
