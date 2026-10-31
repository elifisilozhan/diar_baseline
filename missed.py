import csv
import sys
from pathlib import Path

from pyannote.core import Timeline
from pyannote.database.util import load_rttm

clip = sys.argv[1]
min_len = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
hyp_dir = sys.argv[3] if len(sys.argv) > 3 else "out/speaker-diarization-community-1_all"

offset = None
if Path("offsets.tsv").exists():
    for row in csv.DictReader(open("offsets.tsv"), delimiter="\t"):
        if row["clip"] == clip:
            offset = float(row["offset_s"])
if offset is None:
    offset = {"c_01": 900.0, "c_02": 1200.0, "c_03": 1500.0}[clip[-4:]]
    print("UYARI: offsets.tsv'de yok, yaklasik offset:", offset)

ref = next(iter(load_rttm(f"data/ava-avd-test/rttm/test/{clip}.rttm").values()))
hyp_all = load_rttm(f"{hyp_dir}/{clip}.rttm")
hyp_speech = next(iter(hyp_all.values())).get_timeline().support() if hyp_all else Timeline()


def fmt(t):
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


rows = []
for seg, _, spk in ref.itertracks(yield_label=True):
    for m in Timeline([seg]).extrude(hyp_speech):
        if m.duration >= min_len:
            rows.append((m.start, m.end, spk))

print(f"{clip} | offset {offset:.3f} s | kacirilan parcalar (>= {min_len} s)")
print(f"{'film_bas':>9s} {'film_bit':>9s} {'sure_s':>7s}  konusmaci")
for s, e, spk in sorted(rows):
    print(f"{fmt(offset + s):>9s} {fmt(offset + e):>9s} {e - s:7.1f}  {spk}")
print(f"Toplam: {len(rows)} parca, {sum(e - s for s, e, _ in rows):.1f} s")
