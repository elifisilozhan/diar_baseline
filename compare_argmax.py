import glob, io, wave
from pathlib import Path
import pyarrow.parquet as pq
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

REF_DIR = Path("data/ava-avd-test/rttm/test")
WAV_DIR = Path("data/ava-avd-test/audio/test")
metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
unmatched = []

print(f"{'klip':20s} {'sure_hf':>8s} {'sure_ax':>8s} {'seg_hf':>6s} {'seg_ax':>6s} {'spk_hf':>6s} {'spk_ax':>6s} {'DER':>7s}")
for pf in sorted(glob.glob("data/argmax-ava-avd/data/test-*.parquet")):
    for row in pq.read_table(pf).to_pylist():
        name = Path(row["audio"]["path"] or "").stem
        rttm = REF_DIR / f"{name}.rttm"
        if not rttm.exists():
            unmatched.append(row["audio"]["path"])
            continue

        ref = next(iter(load_rttm(str(rttm)).values()))
        hyp = Annotation(uri=name)
        for i, (s, e, spk) in enumerate(zip(row["timestamps_start"], row["timestamps_end"], row["speakers"])):
            hyp[Segment(s, e), i] = spk

        with wave.open(str(WAV_DIR / f"{name}.wav")) as w:
            dur_hf = w.getnframes() / w.getframerate()
        try:
            with wave.open(io.BytesIO(row["audio"]["bytes"])) as w:
                dur_ax = w.getnframes() / w.getframerate()
        except Exception:
            dur_ax = float("nan")

        der = metric(ref, hyp)
        print(f"{name:20s} {dur_hf:8.1f} {dur_ax:8.1f} {len(list(ref.itertracks())):6d} {len(hyp):6d} "
              f"{len(ref.labels()):6d} {len(hyp.labels()):6d} {der*100:6.2f}%")

print(f"\nEslesen klip: {len(metric.results_)}, eslesmeyen: {len(unmatched)}")
if unmatched:
    print("Eslesmeyen path ornekleri:", unmatched[:5])
print(f"TOPLAM DER (HF ref vs Argmax): {abs(metric)*100:.2f}%")
