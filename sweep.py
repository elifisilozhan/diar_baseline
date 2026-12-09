"""Grid search over AgglomerativeClustering hyper-parameters from cached features.

Loads the pipeline (for its clustering/reconstruct code) and the cached
segmentation + embeddings once, then for every (threshold, min_cluster_size)
pair re-runs clustering on all clips and accumulates DER. Writes one CSV row
per pair. Use on the validation split only; test is for the final report.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
from pyannote.audio import Pipeline
from pyannote.core import SlidingWindow, SlidingWindowFeature
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

p = argparse.ArgumentParser()
p.add_argument("--cache_dir", required=True)
p.add_argument("--ref_dir", required=True)
p.add_argument("--out_csv", required=True)
p.add_argument("--model", default="pyannote/speaker-diarization-3.1")
p.add_argument("--thresholds", default="0.50:1.00:0.05")
p.add_argument("--min_cluster_sizes", default="1,2,3,4,6,8,10,12,15,20")
p.add_argument("--method", default="centroid")
p.add_argument("--constrained", action="store_true")
args = p.parse_args()

pipe = Pipeline.from_pretrained(args.model)
base = pipe.parameters(instantiated=True)
rf = pipe._segmentation.model.receptive_field

a, b, s = (float(x) for x in args.thresholds.split(":"))
thresholds = sorted(set(np.round(np.arange(a, b + 1e-9, s), 4).tolist())
                    | {base["clustering"]["threshold"]})
sizes = [int(x) for x in args.min_cluster_sizes.split(",")]

clips = []
for npz in sorted(Path(args.cache_dir).glob("*.npz")):
    z = np.load(npz)
    sw = z["seg_sw"]
    seg = SlidingWindowFeature(z["seg"], SlidingWindow(start=sw[0], duration=sw[1], step=sw[2]))
    count = pipe.speaker_count(seg, rf, warm_up=(0.0, 0.0))
    ref = next(iter(load_rttm(str(Path(args.ref_dir) / f"{npz.stem}.rttm")).values()))
    clips.append((npz.stem, seg, count, z["emb"], ref))
print(f"{len(clips)} clips loaded, {len(thresholds)} x {len(sizes)} configs", flush=True)


def run(threshold, mcs):
    params = copy.deepcopy(base)
    params["clustering"].update(threshold=threshold, min_cluster_size=mcs, method=args.method)
    pipe.instantiate(params)
    pipe.clustering.constrained_assignment = args.constrained
    metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    n_hyp, n_ref = [], []
    for uri, seg, count, emb, ref in clips:
        hard, _, _ = pipe.clustering(embeddings=emb, segmentations=seg, num_clusters=None,
                                     min_clusters=1, max_clusters=np.inf)
        hard[np.sum(seg.data, axis=1) == 0] = -2
        cnt = SlidingWindowFeature(count.data.copy(), count.sliding_window)
        diar = pipe.to_annotation(pipe.reconstruct(seg, hard, cnt), min_duration_on=0.0,
                                  min_duration_off=pipe.segmentation.min_duration_off)
        diar.uri = uri
        metric(ref, diar)
        n_hyp.append(len(diar.labels()))
        n_ref.append(len(ref.labels()))
    acc, n_hyp, n_ref = metric.accumulated_, np.array(n_hyp), np.array(n_ref)
    pct = lambda k: 100 * acc[k] / acc["total"]
    return dict(threshold=threshold, min_cluster_size=mcs, der=100 * abs(metric),
                fa=pct("false alarm"), miss=pct("missed detection"), conf=pct("confusion"),
                hyp_spk=n_hyp.mean(), ref_spk=n_ref.mean(),
                spk_abs_err=np.abs(n_hyp - n_ref).mean())


Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
rows = []
with open(args.out_csv, "w") as f:
    cols = ["threshold", "min_cluster_size", "der", "fa", "miss", "conf",
            "hyp_spk", "ref_spk", "spk_abs_err"]
    f.write(",".join(cols) + "\n")
    for t in thresholds:
        for m in sizes:
            r = run(t, m)
            rows.append(r)
            f.write(",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
            f.flush()
            print(f"thr={t:.4f} mcs={m:2d}  DER={r['der']:6.2f}  conf={r['conf']:6.2f}  "
                  f"spk {r['hyp_spk']:.2f}/{r['ref_spk']:.2f}", flush=True)

print("\nBest 10 by DER:")
for r in sorted(rows, key=lambda r: r["der"])[:10]:
    print(f"thr={r['threshold']:.4f} mcs={r['min_cluster_size']:2d}  DER={r['der']:6.2f}  "
          f"fa={r['fa']:.2f} miss={r['miss']:.2f} conf={r['conf']:.2f}  spk {r['hyp_spk']:.2f}/{r['ref_spk']:.2f}")
