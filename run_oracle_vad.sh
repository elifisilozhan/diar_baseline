#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p a100q
#SBATCH -J diar_ovad
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o logs/diar_ovad_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar

for MODEL in speaker-diarization-community-1 speaker-diarization-3.1; do
    OUT=out/${MODEL}_oraclevad
    echo "========== $MODEL (oracle VAD) =========="
    python oracle_vad.py --hyp_dir out/${MODEL}_all --out_dir $OUT --embed_model pyannote/$MODEL
    python eval_der.py --hyp_dir $OUT | tee $OUT/der.txt
    python eval_der.py --hyp_dir $OUT --collar 0.25 | tee $OUT/der_c025.txt
done
