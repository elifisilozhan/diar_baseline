import argparse
from pathlib import Path
from pyannote.core import Annotation
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

p = argparse.ArgumentParser()
p.add_argument("--hyp_dir", required=True)
p.add_argument("--ref_dir", default="data/ava-avd-test/rttm/test")
p.add_argument("--collar", type=float, default=0.0)
args = p.parse_args()

metric = DiarizationErrorRate(collar=args.collar, skip_overlap=False)
for hyp_path in sorted(Path(args.hyp_dir).glob("*.rttm")):
    ref = next(iter(load_rttm(str(Path(args.ref_dir) / hyp_path.name)).values()))
    hyp_all = load_rttm(str(hyp_path))
    hyp = next(iter(hyp_all.values())) if hyp_all else Annotation()
    print(f"{hyp_path.stem}\tDER={metric(ref, hyp) * 100:.2f}%")

print(f"\nTOPLAM DER: {abs(metric) * 100:.2f}%  (collar={args.collar})")
metric.report(display=True)
