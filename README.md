# pyannote baseline on AVA-AVD (test)

Audio-only speaker diarization baseline for my audio-visual speaker diarization
project. Two pretrained pyannote pipelines are evaluated on the AVA-AVD test
split (54 clips, Hugging Face copy `ggfox00000/dia-AvaAvd-test`).

## Results

Collar = 0 s, overlapping speech included (pyannote benchmark setting).
Total reference speech: 8556 s.

| Pipeline | DER | False alarm | Missed | Confusion | Total time (54 clips) | Mean / clip* |
|---|---|---|---|---|---|---|
| `speaker-diarization-community-1` | **45.05%** | 10.77% | 16.05% | **18.23%** | 289.4 s | 5.35 s |
| `speaker-diarization-3.1` | 49.08% | 10.77% | 16.05% | 22.26% | 296.0 s | 5.47 s |

\* Excluding the first clip (warm-up).

Comparison with the pyannote model cards (benchmark updated 2025-09):

| | Model card | This run |
|---|---|---|
| 3.1 DER | 49.7 | 49.08 |
| 3.1 FA / Miss / Conf (older 3.1 card, total 50.0) | 10.8 / 15.7 / 23.4 | 10.77 / 16.05 / 22.26 |
| community-1 DER | 44.6 | 45.05 |

Evaluation details: one `DiarizationErrorRate(collar=0.0, skip_overlap=False)`
object accumulated over all clips (total DER = summed error / summed speech, not
a mean of per-clip DERs); no `num_speakers` / `min_speakers` / `max_speakers`
given to the pipelines.

Hardware: 1x NVIDIA A100 80GB PCIe (UHeM Altay, `a100q`).
Software: pyannote.audio 4.0.7, pyannote.metrics 4.1, torch 2.14.1+cu126.

**Observations**

- 3.1 reaches 49.08% vs. 49.7% on the model card, community-1 45.05% vs. 44.6%:
  both within 1 point, so the setup reproduces the official evaluation.
- False alarm and missed detection are identical for both pipelines: they share
  the same segmentation model, so speech detection is the same.
- The whole gain of community-1 comes from **speaker confusion** (-4.0 pts),
  i.e. better speaker assignment.
- Remaining error is dominated by missed speech (16%) and confusion (18%);
  these are the main targets for adding visual cues.

## Repository layout

```
diarize.py        # runs a pyannote pipeline on all WAVs, writes RTTM + timing.tsv
eval_der.py       # computes per-clip and total DER with pyannote.metrics
run_one.sh        # SLURM job: 1 clip, community-1 (smoke test)
run_all.sh        # SLURM job: 54 clips, community-1 and 3.1
requirements.txt  # exact package versions
out/              # RTTM outputs, timing.tsv and der.txt per pipeline
```

`data/` and `logs/` are not tracked.

## Setup (UHeM Altay)

Miniforge in the home directory:

```bash
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
source $HOME/miniforge3/bin/activate
```

Environment:

```bash
conda create -n diar python=3.11 ffmpeg -c conda-forge -y
conda activate diar
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' > $CONDA_PREFIX/etc/conda/activate.d/libstdcxx.sh
export TMPDIR=~/tmp && mkdir -p $TMPDIR
pip install --no-cache-dir -r requirements.txt
```

Hugging Face: accept the user conditions for `pyannote/speaker-diarization-community-1`,
`pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`, then log in
with a **read** token (`hf auth login`).

Data and models (on the login node; compute nodes are offline):

```bash
hf download ggfox00000/dia-AvaAvd-test --repo-type dataset --local-dir data/ava-avd-test
python -c "from pyannote.audio import Pipeline; Pipeline.from_pretrained('pyannote/speaker-diarization-community-1'); Pipeline.from_pretrained('pyannote/speaker-diarization-3.1')"
```

## Running

```bash
mkdir -p logs out
sbatch run_one.sh   # smoke test
sbatch run_all.sh   # full evaluation (~10 min on one A100)
grep -E "==========|TOPLAM" logs/diar_all_<jobid>.out
```

## Pitfalls encountered

- **CUDA version.** A plain `pip install pyannote.audio` pulls a CUDA 13 build of
  torch, but the Altay driver supports CUDA <= 12.5. Torch must come from the
  `cu126` index (handled by the first line of `requirements.txt`).
- **`/tmp` too small.** The login node `/tmp` is a shared 8 GB tmpfs; large
  wheels fail with `No space left on device`. Set `TMPDIR=~/tmp`.
- **`CXXABI_1.3.15 not found`.** Importing torch first loads the old system
  `libstdc++`, which breaks conda's `sqlite3`/ICU. Fixed by putting
  `$CONDA_PREFIX/lib` first in `LD_LIBRARY_PATH` (activate.d script above; also
  set in the job scripts).
- **Offline compute nodes.** Jobs use `HF_HUB_OFFLINE=1` and read models from cache.
- **Silent failures.** Job scripts use `set -e`; without it a crashed
  `diarize.py` still produced a misleading 0% DER.
- **Billing.** Altay bills the whole node (64 cores) and `a100q`/`gpu2dq` at 2x,
  i.e. ~128 CPU-hours per wall-clock hour on one GPU node.

## Notes

- **Data verification.** The HF copy is not an official release, so it was
  checked against the official repo (`showlab/AVA-AVD`, copy of `zcxu-eric/AVA-AVD`):
  - Clip list: the 54 clips match the official `dataset/split/test.list` exactly.
  - Clip extraction: the official `dataset/scripts/preprocessing.py` cuts each clip
    from the movie audio between the first label start and the last label end of
    its RTTM, and stores that start as the clip offset. In clip time, labels must
    therefore start at 0 s and end at the clip duration. This holds for all 54 HF
    clips (16 kHz mono WAV, max deviation 0.1 s).
  - Sanity check: 3.1 DER (49.08%) and community-1 DER (45.05%) match the model
    card values (49.7% / 44.6%) within 1 point.
  - Label content: the official RTTMs are not in either GitHub repo (nor in their
    git history), so labels were cross-checked against an independent copy,
    `argmaxinc/ava-avd` (test split, part of Argmax's SDBench). Using our RTTMs as
    reference and Argmax labels as hypothesis (`compare_argmax.py`): 54/54 clips
    matched, 52 identical (0.00% DER), total DER 0.01%. Differences:
    `kMy-6RtoOVU_c_01` has one extra segment in our copy (0.69% DER), and the
    Argmax audio of `IKdBLciu_-A_c_01` is 3.5 s shorter (labels identical).
- No UEM is used; pyannote.metrics approximates it by the union of reference
  and hypothesis extents. Since each clip is cut from its first to its last
  label, this is effectively the whole clip, i.e. the natural evaluation region.
- pyannote disables TF32 by default for reproducibility.

## Reference

Xu et al., *AVA-AVD: Audio-Visual Speaker Diarization in the Wild*, ACM MM 2022.
