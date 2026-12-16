"""DER'in yanına konuşmacı bazlı ölçüler: JER ve kişi sayısı hatası.

DER süreyle ağırlıklı: az konuşan bir kişinin tamamen kaybolması toplamda
küçük görünür. JER (DIHARD II) her referans konuşmacıyı eşit sayar.
Tek metrik nesneleri bütün kliplerde biriktirir (eval_der.py ile aynı mantık):
JER = bütün kliplerdeki referans konuşmacıların JER'lerinin ortalaması.

Kullanım:
    python eval_jer.py --hyp_dir out/speaker-diarization-3.1_all
    python eval_jer.py --hyp_dir out/visual_only_t055 --collar 0
"""
import argparse
from pathlib import Path

from pyannote.core import Annotation
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

p = argparse.ArgumentParser()
p.add_argument("--hyp_dir", required=True)
p.add_argument("--ref_dir", default="data/ava-avd-test/rttm/test")
p.add_argument("--collar", type=float, default=0.0)
args = p.parse_args()

der = DiarizationErrorRate(collar=args.collar, skip_overlap=False)
jer = JaccardErrorRate(collar=args.collar, skip_overlap=False)

n_ref = n_hyp = n_own = 0
count_err = []
print("klip\tDER\tJER\tref_kisi\tsis_kisi\tkendi_etiketi")
for hyp_path in sorted(Path(args.hyp_dir).glob("*.rttm")):
    ref = next(iter(load_rttm(str(Path(args.ref_dir) / hyp_path.name)).values()))
    hyp_all = load_rttm(str(hyp_path))
    hyp = next(iter(hyp_all.values())) if hyp_all else Annotation()
    d = der(ref, hyp)
    j = jer(ref, hyp)
    # "kendi etiketi olan" = Macar eşleştirmesinde bir sistem etiketiyle eşleşen
    # ve o etiketle en az bir an örtüşen referans kişi
    mapping = der.optimal_mapping(ref, hyp)  # {sistem etiketi: referans etiketi}
    own = sum(
        1 for h, r in mapping.items()
        if ref.label_timeline(r).crop(hyp.label_timeline(h)).duration() > 0
    )
    count_err.append(abs(len(hyp.labels()) - len(ref.labels())))
    n_ref += len(ref.labels())
    n_hyp += len(hyp.labels())
    n_own += own
    print(f"{hyp_path.stem}\t{d * 100:.2f}\t{j * 100:.2f}\t"
          f"{len(ref.labels())}\t{len(hyp.labels())}\t{own}")

print(f"\nTOPLAM (collar={args.collar})")
print(f"DER : {abs(der) * 100:.2f}%")
print(f"JER : {abs(jer) * 100:.2f}%  (her referans konuşmacı eşit ağırlıkta)")
print(f"Kişi sayısı: referans {n_ref}, sistem {n_hyp}, "
      f"klip başına mutlak hata ortalaması {sum(count_err) / len(count_err):.2f}")
print(f"Kendi etiketini alan referans kişi: {n_own} / {n_ref}")
