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

## Where does the error come from? (oracle experiments)

Three oracle runs isolate the stages of the pyannote pipeline
(segmentation -> embedding -> clustering). Collar 0, overlap included.

| community-1 | DER | FA | Miss | Confusion |
|---|---|---|---|---|
| System (no oracle) | 45.05 | 10.77 | 16.05 | 18.23 |
| Oracle clustering | 34.68 | 10.77 | 16.05 | 7.86 |
| Oracle VAD (approx.) | 28.13 | 0.94 | 3.93 | 23.26 |
| Oracle VAD, collar 0.25 | 25.46 | 0.72 | 3.06 | 21.68 |

| 3.1 | DER | FA | Miss | Confusion |
|---|---|---|---|---|
| System (no oracle) | 49.08 | 10.77 | 16.05 | 22.26 |
| Oracle clustering | 34.68 | 10.77 | 16.05 | 7.86 |
| Oracle VAD (approx.) | 32.91 | 0.94 | 3.93 | 28.04 |
| Oracle VAD, collar 0.25 | 30.41 | 0.72 | 3.06 | 26.64 |

- **Oracle clustering** (`--oracle_clustering`): pyannote's own
  `OracleClustering` assigns each local (10 s chunk) speaker to the reference
  speaker it overlaps most; embeddings are not used. FA/miss are unchanged, so
  only clustering is replaced. Both pipelines give identical results, as
  expected (same segmentation model). **Embedding + clustering accounts for
  ~10.4 DER points** (confusion 18.23 -> 7.86); the remaining 7.86 is confusion
  inside the segmentation chunks.
- **Oracle VAD** (`oracle_vad.py`, post-processing of the system RTTMs):
  hypothesis speech outside reference speech is removed, and reference speech
  that pyannote missed is assigned to the closest hypothesis speaker (cosine
  similarity of the pipeline's own speaker embedding; temporally nearest
  speaker for gaps < 0.5 s, which are 3665 of 4221 gaps). Remaining FA/miss
  comes from overlapping speech. Confusion rises by ~5 points because filled
  gaps are partly mis-assigned, so **speech detection accounts for roughly
  17-22 DER points**. This is an approximation, not a native oracle-VAD
  pipeline.
- **Forcing `num_speakers` is not a valid oracle for community-1.** With the
  true speaker count, community-1 goes from 45.05 to 49.23 (3.1: 49.08 ->
  49.27). In `VBxClustering`, whenever the requested count differs from the
  count VBx found, the VBx result is discarded and replaced by KMeans on the
  raw (non-PLDA) embeddings with constrained assignment disabled
  (`pyannote/audio/pipelines/clustering.py`). VBx found the right count in only
  8 of 54 clips, so this run mostly measures KMeans, not counting.
- **Comparison with AVR-Net.** The AVA-AVD paper reports 20.57% DER for AVR-Net
  under "Oracle VAD, GT AVC, 0.25 s" (Papers with Code). Audio-only
  community-1 with approximate oracle VAD and a 0.25 s collar reaches 25.46%.
  The protocols are not identical (AVR-Net also uses ground-truth visual
  information), so this is only a rough reference.

Approximate error budget for community-1:

| Source | DER points | Can visual cues help? |
|---|---|---|
| Speech detection (FA + miss) | 17-22 | Partly: lip motion for on-screen speakers; not for off-screen speech or songs |
| Clustering across the clip | ~10 | Yes: faces are strong identity cues |
| Confusion inside segmentation chunks | ~8 | Probably little |

## Per-clip error analysis

`analyze_errors.py` (output in `analysis/community-1/per_clip.csv`):

- Per-clip DER ranges from 12.9% to 88.3%; per-film DER from 23.8% to 64.5%.
  The 10 worst clips hold only 30% of the total error, so the problem is broad.
- Dominant error type: confusion in 29 clips, miss in 21, FA in 4.
- pyannote **under-counts speakers** in 41 of 54 clips (mean -2.6; worst clip
  `IKdBLciu_-A_c_02`: 13 reference speakers, 2 found). Confusion grows with the
  counting error (DER 32.7 when the count is right, 55.1 when 4+ speakers are
  missing).
- Missed speech correlates with overlapping speech across clips (r = 0.68).
- Listening check, `4ZpjKfu6Cl8_c_01` (film time 19:01-19:48, speaker `spk06`):
  the reference marks the vocals of a background song as a speaker; on screen,
  people move their lips but are not heard. pyannote does not treat singing as
  speech. About half of the missed speech in this clip comes from these
  vocals, i.e. from a labelling convention. Such scenes could also mislead a
  visual active-speaker model.

## Inside the 3.1 clustering: where are speakers lost?

pyannote 3.1 uses `AgglomerativeClustering`
(`pyannote/audio/pipelines/clustering.py`) with `method=centroid`,
`threshold=0.7046` (Euclidean distance between unit-normalized embeddings,
i.e. two groups merge when their centroid cosine similarity is above ~0.75),
`min_cluster_size=12` and unconstrained final assignment. Decision steps:

1. `filter_embeddings`: only chunk-local speakers with at least 20% (2 s) of
   single-speaker frames in a 10 s chunk take part in building clusters.
2. `linkage` + `fcluster`: centroid-linkage dendrogram cut at `threshold`.
3. Small-cluster rule: clusters with fewer than `min_cluster_size` embeddings
   are not kept as speakers; each is merged into the closest large cluster.
4. `assign_embeddings`: all embeddings (also the filtered ones) go to the
   closest centroid.

`trace_clustering.py` runs the unchanged pipeline (DER 49.08%, identical to
the normal run) and records, for each of the 430 reference speakers, the
last stage it survives. Chunk-local speakers are mapped to reference speakers
with the same permutation as pyannote's `OracleClustering`; "own cluster"
means the speaker is the majority label of a cluster.

| Stage | Speakers kept | Lost | Median speech of kept speakers |
|---|---|---|---|
| Found by segmentation in some chunk | 403 | 27 | 12.6 s |
| Passes the 2 s filter (step 1) | 385 | 18 | 13.4 s |
| Own cluster after threshold cut (step 2) | 357 | 28 | 15.0 s |
| **Own cluster survives `min_cluster_size` (step 3)** | **205** | **152** | 26.2 s |
| Own speaker in final output (step 4) | 208 | (-3) | 25.6 s |

- The small-cluster rule is by far the main loss: 152 of the 357 speakers that
  had their own cluster are merged into another speaker.
- 222 reference speakers end without their own output speaker; median speech
  4.8 s, 1799 s in total (21% of all reference speech), all of which becomes
  confusion.
- This is a concrete target for visual information: keep a small cluster as a
  separate speaker when it matches a distinct face track.
- Caveat: the majority-based "own cluster" criterion is coarse (the -3 in the
  last row is an artefact of it).

Example, `4ZpjKfu6Cl8_c_01` (worst clip for 3.1, DER 90.24%): 15 reference
speakers, only 2 keep their own output speaker. One is lost at the 2 s filter
(1 s of speech), one at the threshold cut, and the other 11 at the
small-cluster rule. Two different failure modes show up:

- Speakers who talk very little (0.5-2.5 s, e.g. `spk03`, `spk11`, `spk14`):
  too few embeddings to form a large cluster.
- Speakers with enough speech but an inconsistent voice (`spk04`: 12 s and 31
  embeddings, `spk05`: 10 s and 25): their embeddings are spread over several
  small clusters, each of which is swallowed by another speaker.
- `spk06` (29 s) is the background song vocal (see below): segmentation detects
  it in only 4 chunks, so it never forms a large cluster.

## When visual cues help, and when they mislead

In `4ZpjKfu6Cl8_c_01` at film time 19:01-19:48 the only audible "speaker" is
the vocal of a background song, while on screen people talk silently (lip
motion without matching sound). The reference labels the vocal as speaker
`spk06`; pyannote's segmentation mostly does not treat it as speech (an
interpretation of the missed-speech list and of listening to the scene, not a
verified property of the model).

Here visual information would not help and could hurt: a system trusting lip
motion would attribute the song to an on-screen person. Films contain many
such audio-visual mismatches (background songs, voice-over narration,
off-screen speakers, the camera showing the listener). A visual cue should
therefore only be used when audio and video agree; active speaker detection
models that score lip-audio synchrony (TalkNet, LR-ASD) are expected to give
low scores in such scenes, which is worth testing on this clip.

## Data leakage check

`leak/leak_check.py`, with the official AVA-AVD splits and AVA ActiveSpeaker v1.0
annotation lists:

- AVA-AVD train (81 films), val (18) and test (18) share no film.
- None of the 18 test films is in AVA ActiveSpeaker **train**; all 18 are in
  ActiveSpeaker **val**.
- Consequences for the visual part: active speaker detection models trained on
  ActiveSpeaker train only are safe; models trained or selected on
  ActiveSpeaker val have seen the test films. ActiveSpeaker val labels and face
  tracks must not be used as system input, only for clearly marked oracle
  analyses.

## Clip offsets in the original videos

`align_offsets.py` finds where each clip starts in the AVA movie by
cross-correlating the clip audio (HF copy) with the movie audio (ffmpeg, mono,
16 kHz). Each clip is aligned with its first and its last 30 s to detect drift.
For `4ZpjKfu6Cl8` (3 clips): offsets 900.003 / 1200.003 / 1500.097 s,
normalized correlation 1.0000 at both ends, drift 0.00 ms, i.e. the HF clips
are sample-exact cuts of the AVA video audio. `missed.py` lists missed
reference segments in film time for watching the scenes.

All 18 test films (54 clips) are aligned in `offsets.tsv` and the validation
films in `offsets_val.tsv` (`prep_offsets.sh`, `prep_offsets_val.sh`;
`fix_val_offsets.sh` retries films missing from the AVA file list). The 54 test
clips are cut from the movies with `dl_films.sh` (download, login node) and
`run_cut.sh` (ffmpeg, SLURM CPU job) for the visual experiments.

## Clustering experiments (3.1, cached features)

`cache_features.py` runs 3.1 once per split and stores the inputs of the
clustering step (segmentation, speaker count, chunk embeddings) through the
pipeline hook. `recluster.py` and `sweep.py` then replay only clustering +
reconstruction on CPU; `recluster.py` reproduces the full-pipeline DER exactly.
All hyper-parameters are selected on the **validation** split
(`analysis/sweep_3.1/*.csv`); test is only used for the final numbers.

Validation (best configuration per variant):

| Clustering | threshold / min_cluster_size | DER | Conf. | Speakers hyp / ref |
|---|---|---|---|---|
| centroid, 3.1 threshold | 0.7046 / 10 | 53.54 | 22.64 | 6.15 / 7.30 |
| centroid, tuned | 0.75 / 10 | 51.60 | 20.70 | 5.26 / 7.30 |
| centroid + constrained assignment | 0.75 / 10 | 51.83 | 20.93 | 5.24 / 7.30 |
| **average linkage** | **0.60 / 10** | **49.52** | **18.62** | 5.07 / 7.30 |

Test (collar 0), with a paired bootstrap over clips (`bootstrap_der.py`,
2000 resamples, 95% interval of the DER difference):

| Comparison | DER | Difference | 95% interval |
|---|---|---|---|
| 3.1 default -> community-1 (VBx) | 49.08 -> 45.05 | -4.04 | [-6.14, -1.98] |
| 3.1 default -> average linkage | 49.08 -> 46.69 | -2.40 | [-4.87, -0.03] |
| 3.1 default -> tuned centroid (threshold effect) | 49.08 -> 48.41 | -0.67 | [-2.75, +1.38] |
| tuned centroid -> average (linkage effect) | 48.41 -> 46.69 | -1.73 | [-3.89, +0.61] |

- FA and miss are identical in all runs; only confusion changes.
- Most of the average-linkage gain comes from the linkage, not the threshold.
  Average linkage predicts *fewer* speakers than tuned centroid (5.89 vs 6.19
  per clip) but gives 59 more reference speakers their own output speaker
  (`analysis/trace_avg`, 267 vs 208): purer clusters, fewer minor speakers
  swallowed by a dominant one.
- The validation gain (-4.0) shrinks on test (-2.4).
- Constrained assignment does not help centroid clustering.

## Visual: LR-ASD on the test set

LR-ASD (`pretrain_AVA` weights, `Columbia_test.py`) was run on all 54 test
clips (`lrasd/run_asd_all.sh`, SLURM array; only `tracks.pckl` / `scores.pckl`
are kept per clip). `lrasd/asd_baseline.py` compares the speaking face tracks
(score > 0) with the reference and builds simple audio-visual baselines on top
of the pyannote output.

Coverage (135.8 min of reference speech):

- 43.5% of reference speech has a visible speaking face.
- 94 of 430 reference speakers are never seen speaking, but they hold only
  8.4% of the speech: 91.6% of speech belongs to speakers seen speaking at
  least once.
- 5.4% of the "speaking" face time has no reference speech.
- Track purity: 90.8% (1745 speaking tracks).

DER (collar 0, %):

| System | 3.1 | Conf. | community-1 | Conf. |
|---|---|---|---|---|
| audio only | 49.08 | 22.26 | 45.05 | 18.23 |
| + majority vote inside each speaking track | 49.42 | 22.61 | 45.32 | 18.51 |
| + vote and fill pyannote silences | 49.72 | 22.77 | 45.59 | 18.64 |
| upper bound (reference inside speaking-face frames) | 36.31 | 13.37 | 34.27 | 11.34 |

With collar 0.25 (3.1): 39.06 / 39.40 / 39.55 / 27.82.

- The upper bound shows a large potential (-12.8 points for 3.1, confusion
  almost halved), but frame-level relabelling inside a track does not capture
  it: when pyannote merges two speakers, the track's majority label is itself
  the wrong speaker, and ~9% of tracks are impure (e.g. the listener's face).
  Visual information has to enter at the **cluster** level.

### Visual-only baseline

`lrasd/face_embed.py` embeds every face track with FaceNet (VGGFace2; up to 10
crops per track, speaking frames first, L2-normalised mean).
`lrasd/visual_diar.py` clusters the speaking tracks (at least 5 frames with
LR-ASD score > 0) by face identity (AHC, average linkage, cosine distance);
each face cluster is one speaker, active wherever one of its tracks speaks.
This is the same kind of system as V-AHC (TalkNet + FaceNet) in Pan et al.

| Threshold | DER (c=0) | FA | Miss | Conf. | Speakers / clip | DER (c=0.25) |
|---|---|---|---|---|---|---|
| 0.30 | 70.31 | 4.05 | 58.47 | 7.78 | 11.15 | 65.26 |
| 0.40 | 67.75 | 4.05 | 58.48 | 5.21 | 8.69 | 62.50 |
| 0.50 | 67.70 | 4.02 | 58.48 | 5.20 | 7.13 | 62.47 |
| 0.60 | 68.33 | 3.99 | 58.50 | 5.83 | 5.85 | 63.14 |
| 0.70 | 69.89 | 3.93 | 58.51 | 7.45 | 4.85 | 64.83 |

Reference: 7.96 speakers per clip. The result is flat between 0.4 and 0.6.

**Threshold selected on validation:** 0.55 (validation DER 70.30; see below).
Test with 0.55: **68.25** (FA 4.01, miss 58.50, conf. 5.74, 6.59 speakers per
clip), **63.08** with collar 0.25.

- Better than Pan et al.'s visual-only V-AHC (66.3 with collar 0.25).
- Miss is very high (58.5%): only 43.5% of the speech has a visible speaking
  face.
- Confusion is very low (5.2% vs 22.3% for 3.1 audio). Relative to the speech
  each modality labels, roughly 12.5% (visual) vs 26.5% (audio): faces separate
  identities about twice as cleanly.
- Face clusters get the speaker count closer to the reference (7.1 vs 8.0)
  than pyannote (5-6), whose main error is swallowing minor speakers.

### All baselines (test, collar 0)

| System | Type | DER | FA | Miss | Conf. |
|---|---|---|---|---|---|
| pyannote 3.1 | audio | 49.08 | 10.77 | 16.05 | 22.26 |
| community-1 | audio | 45.05 | 10.77 | 16.05 | 18.23 |
| FaceNet + AHC (threshold 0.55, chosen on val.) | visual | 68.25 | 4.01 | 58.50 | 5.74 |
| 3.1 + LR-ASD majority vote | audio-visual | 49.42 | 10.77 | 16.04 | 22.61 |
| *upper bound (reference in speaking-face frames)* | *analysis* | *36.31* | *8.80* | *14.14* | *13.37* |

### Validation split (same pipeline, `run_vis_val.sh`)

LR-ASD was also run on the 54 validation clips (`prep_val_all.sh` prepares
the clips, `lrasd/run_asd_val.sh` runs LR-ASD), so that visual
hyper-parameters can be chosen without looking at test.

| | Validation | Test |
|---|---|---|
| Speech with a visible speaking face | 40.5% | 43.5% |
| Speakers never seen speaking | 95 / 394 (7.2% of speech) | 94 / 430 (8.4%) |
| Speaking-face time without reference speech | 5.3% | 5.4% |
| Track purity | 91.0% | 90.8% |
| pyannote 3.1 | 55.16 | 49.08 |
| + majority vote | 55.38 | 49.42 |
| upper bound | 42.12 (-13.0) | 36.31 (-12.8) |

Visual-only on validation (collar 0): threshold 0.35 / 0.40 / 0.45 / 0.50 /
0.55 / 0.60 -> DER 72.52 / 70.83 / 70.58 / 70.42 / **70.30** / 70.79
(reference 7.30 speakers per clip; 5.33 face clusters at 0.55).
The two splits behave the same way: the vision potential (about -13 points)
and the failure of frame-level relabelling are not specific to test.

Audio finds most of the speech but confuses identities; vision finds little of
the speech but separates identities well. Next step: use face clusters as
identity and speaker-count anchors inside the audio clustering.

## Repository layout

```
diarize.py          # runs a pyannote pipeline on all WAVs, writes RTTM + timing.tsv
                    #   --oracle_ref_dir: pass the true num_speakers
                    #   --oracle_clustering: use pyannote's OracleClustering
eval_der.py         # computes per-clip and total DER with pyannote.metrics
analyze_errors.py   # per-clip error table + timeline plots of the worst clips
oracle_vad.py       # approximate oracle-VAD post-processing of system RTTMs
compare_argmax.py   # label cross-check against argmaxinc/ava-avd
leak/leak_check.py  # film overlap between AVA-AVD splits and AVA ActiveSpeaker
align_offsets.py    # clip offsets in the original AVA videos
missed.py           # missed segments of one clip, in film time
trace_clustering.py # stage-by-stage trace of 3.1 AgglomerativeClustering
run_one.sh          # SLURM: 1 clip, community-1 (smoke test)
run_all.sh          # SLURM: 54 clips, community-1 and 3.1
run_oracle.sh       # SLURM: oracle num_speakers
run_oracle_clust.sh # SLURM: oracle clustering
run_oracle_vad.sh   # SLURM: oracle VAD
run_trace.sh        # SLURM: clustering trace (3.1)
count_limits.py     # how often the reference exceeds pyannote's speaker limits
cache_features.py   # caches segmentation, speaker count and embeddings (3.1)
recluster.py        # replays clustering from the cache with other parameters
sweep.py            # clustering grid search on validation
bootstrap_der.py    # paired bootstrap of the DER difference of two systems
prepare_val.py      # validation WAV + RTTM from the argmaxinc/ava-avd parquet
prep_offsets*.sh    # download films, run align_offsets.py, delete films
fix_val_offsets.sh  # retries validation films missing from the AVA list
dl_films.sh         # downloads test films whose clips are missing
run_cut.sh          # SLURM: cuts the 54 test clips with ffmpeg
run_cache.sh, run_sweep.sh, run_avg.sh, run_final.sh, run_recluster.sh,
run_avg_test.sh, run_trace_avg.sh   # SLURM wrappers of the experiments above
lrasd/              # copies of the scripts kept next to the LR-ASD repo
  run_asd_all.sh    #   SLURM array: LR-ASD on all clips, keeps only .pckl results
  asd_vs_ref.py, asd_summary.py   # pilot analyses (one clip)
  asd_baseline.py   #   coverage, majority-vote baselines, upper bound
  face_embed.py     #   FaceNet embedding per face track
  visual_diar.py    #   visual-only diarization (AHC over speaking tracks)
requirements.txt    # exact package versions
out/                # RTTM outputs, timing.tsv and der.txt per run
analysis/           # per-clip CSVs, plots, clustering trace and sweeps
offsets.tsv         # clip offsets of the 54 test clips
offsets_val.tsv     # clip offsets of the validation clips
KOD_REHBERI.md      # code reading guide (Turkish)
```

The scripts in `lrasd/` are copies; the originals run from `~/LR-ASD` (a clone
of `Junhua-Liao/LR-ASD`) and read/write `~/LR-ASD/clips` and `~/LR-ASD/results`.

`data/`, `logs/`, `videos/` and the downloaded archives in `leak/` are not
tracked. `leak/leak_check.py` expects the AVA-AVD split lists
(`https://raw.githubusercontent.com/showlab/AVA-AVD/main/dataset/split/{train,val,test}.list`)
and `ava_activespeaker_{train,val}_v1.0.tar.bz2`
(`https://s3.amazonaws.com/ava-dataset/annotations/`) in the same folder.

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

# error analysis and oracle experiments
python analyze_errors.py --hyp_dir out/speaker-diarization-community-1_all --out_dir analysis/community-1
sbatch run_oracle_clust.sh   # oracle clustering (~10 min)
sbatch run_oracle_vad.sh     # oracle VAD on existing RTTMs (~2 min)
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
