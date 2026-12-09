"""Convert the argmaxinc/ava-avd validation parquet into WAV + RTTM files."""
import glob
from pathlib import Path

import pyarrow.parquet as pq

out_audio = Path("data/ava-avd-val/audio")
out_rttm = Path("data/ava-avd-val/rttm")
out_audio.mkdir(parents=True, exist_ok=True)
out_rttm.mkdir(parents=True, exist_ok=True)

clips = []
for pf in sorted(glob.glob("data/argmax-ava-avd/data/validation-*.parquet")):
    for row in pq.read_table(pf).to_pylist():
        clip = Path(row["audio"]["path"]).stem
        clips.append(clip)
        (out_audio / f"{clip}.wav").write_bytes(row["audio"]["bytes"])
        with open(out_rttm / f"{clip}.rttm", "w") as f:
            for s, e, spk in zip(row["timestamps_start"], row["timestamps_end"], row["speakers"]):
                f.write(f"SPEAKER {clip} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n")

print("Yazilan klip sayisi:", len(clips))

film = lambda c: c.rsplit("_c_", 1)[0]
official = [l.strip() for l in open("leak/val.list") if l.strip()]
test = [l.strip() for l in open("leak/test.list") if l.strip()]
print("Resmi val.list ile ayni mi:", sorted(clips) == sorted(official))
print("Test filmleriyle ortak film:", sorted({film(c) for c in clips} & {film(c) for c in test}) or "yok")
