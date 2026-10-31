import argparse, time
from pathlib import Path
import torch
from pyannote.audio import Pipeline

try:  # hesaplama makinesinde internet yok, telemetriyi kapat
    from pyannote.audio.telemetry import set_telemetry_metrics
    set_telemetry_metrics(False)
except Exception:
    pass

p = argparse.ArgumentParser()
p.add_argument("--model", default="pyannote/speaker-diarization-community-1")
p.add_argument("--audio_dir", default="data/ava-avd-test/audio/test")
p.add_argument("--out_dir", required=True)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--oracle_ref_dir", default=None)
p.add_argument("--oracle_clustering", default=None)
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, flush=True)
pipeline = Pipeline.from_pretrained(args.model)
pipeline.to(device)
if args.oracle_clustering:
    from pyannote.audio.pipelines.clustering import OracleClustering
    pipeline.klustering = "OracleClustering"
    pipeline.clustering = OracleClustering(metric="not_applicable")
    pipeline._expects_num_speakers = True
print("clustering:", type(pipeline.clustering).__name__, flush=True)

out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
wavs = sorted(Path(args.audio_dir).glob("*.wav"))
if args.limit:
    wavs = wavs[:args.limit]

total = 0.0
with open(out / "timing.tsv", "w") as tf:
    tf.write("clip\tseconds\n")
    for wav in wavs:
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        kwargs = {}
        if args.oracle_ref_dir:
            ref_rttm = Path(args.oracle_ref_dir) / f"{wav.stem}.rttm"
            kwargs["num_speakers"] = len({l.split()[7] for l in open(ref_rttm) if l.strip()})
        inp = str(wav)
        if args.oracle_clustering:
            from pyannote.database.util import load_rttm
            ref = next(iter(load_rttm(str(Path(args.oracle_clustering) / f"{wav.stem}.rttm")).values()))
            inp = {"audio": str(wav), "uri": wav.stem, "annotation": ref}
        result = pipeline(inp, **kwargs)
        if device.type == "cuda": torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        total += dt
        diar = getattr(result, "speaker_diarization", result)  # community-1 / 3.1 farki
        with open(out / f"{wav.stem}.rttm", "w") as f:
            diar.write_rttm(f)
        tf.write(f"{wav.stem}\t{dt:.3f}\n")
        print(f"{wav.stem}: {dt:.2f} s", flush=True)

print(f"TOPLAM: {len(wavs)} klip, {total:.2f} s")
