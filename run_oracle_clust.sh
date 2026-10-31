#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p a100q
#SBATCH -J diar_oclust
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o logs/diar_oclust_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar
REF=data/ava-avd-test/rttm/test

for MODEL in speaker-diarization-community-1 speaker-diarization-3.1; do
    OUT=out/${MODEL}_oracleclust
    echo "========== $MODEL (oracle clustering) =========="
    python diarize.py --model pyannote/$MODEL --out_dir $OUT --oracle_clustering $REF
    python eval_der.py --hyp_dir $OUT | tee $OUT/der.txt
done
