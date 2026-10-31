"""Per-clip error analysis for pyannote diarization outputs on AVA-AVD.

For each clip: DER and its components (FA / miss / confusion, % of reference
speech), dominant error type, reference vs. hypothesis speaker count, and the
share of reference speech with overlapping speakers. Results are sorted by DER
and saved to per_clip.csv. Timeline plots (reference vs. hypothesis) are saved
for the worst clips; hypothesis labels are renamed with the optimal mapping so
that the same person has the same label in both rows.
"""
import argparse
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyannote.core import Annotation, Segment, notebook
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

p = argparse.ArgumentParser()
p.add_argument("--hyp_dir", required=True)
p.add_argument("--ref_dir", default="data/ava-avd-test/rttm/test")
p.add_argument("--out_dir", required=True)
p.add_argument("--plot_worst", type=int, default=4)
args = p.parse_args()

out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
rows, pairs = [], {}

for hyp_path in sorted(Path(args.hyp_dir).glob("*.rttm")):
    clip = hyp_path.stem
    ref = next(iter(load_rttm(str(Path(args.ref_dir) / hyp_path.name)).values()))
    hyp_all = load_rttm(str(hyp_path))
    hyp = next(iter(hyp_all.values())) if hyp_all else Annotation(uri=clip)

    c = metric(ref, hyp, detailed=True)
    tot = c["total"]
    speech = ref.get_timeline().support().duration()
    overlap = ref.get_overlap().duration()
    fa, miss, conf = (100 * c[k] / tot for k in ("false alarm", "missed detection", "confusion"))
    dominant = max((("FA", fa), ("miss", miss), ("confusion", conf)), key=lambda x: x[1])[0]
    rows.append(dict(
        clip=clip, der=100 * c["diarization error rate"], fa=fa, miss=miss, conf=conf,
        dominant=dominant, ref_spk=len(ref.labels()), hyp_spk=len(hyp.labels()),
        overlap_pct=100 * overlap / speech, speech_s=tot,
    ))
    pairs[clip] = (ref, hyp)

df = pd.DataFrame(rows).sort_values("der", ascending=False).round(2)
df["spk_err"] = df["hyp_spk"] - df["ref_spk"]
df.to_csv(out / "per_clip.csv", index=False)

pd.set_option("display.width", 200)
print("=== En kotu 10 klip ===")
print(df.head(10).to_string(index=False))
print("\n=== En iyi 5 klip ===")
print(df.tail(5).to_string(index=False))
print("\n=== Baskin hata turu sayilari ===")
print(df["dominant"].value_counts().to_string())
print("\n=== Konusmaci sayisi hatasi (hyp - ref) ===")
print(df["spk_err"].describe().round(2).to_string())
print(f"Eksik sayilan klip: {(df.spk_err < 0).sum()}, fazla: {(df.spk_err > 0).sum()}, dogru: {(df.spk_err == 0).sum()}")
print("\n=== DER ile korelasyon ===")
print(df[["der", "ref_spk", "overlap_pct", "conf", "miss", "fa"]].corr()["der"].round(2).to_string())
print(f"\nTOPLAM DER (kontrol): {abs(metric) * 100:.2f}%")

for clip in df["clip"].head(args.plot_worst):
    ref, hyp = pairs[clip]
    hyp_mapped = hyp.rename_labels(metric.optimal_mapping(ref, hyp))
    end = ref.get_timeline().extent().end
    if len(hyp):
        end = max(end, hyp.get_timeline().extent().end)
    notebook.crop = Segment(0, end)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(18, 6), sharex=True)
    notebook.plot_annotation(ref, ax=a1, time=False, legend=True)
    a1.set_title(f"{clip} - REFERANS")
    notebook.plot_annotation(hyp_mapped, ax=a2, time=True, legend=True)
    der = df.loc[df["clip"] == clip, "der"].item()
    a2.set_title(f"{clip} - PYANNOTE (DER {der:.1f}%)")
    fig.tight_layout()
    fig.savefig(out / f"{clip}.png", dpi=110)
    plt.close(fig)

print(f"\nCSV ve gorseller: {out}/")
