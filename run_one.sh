#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p a100q
#SBATCH -J diar_one
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH -o logs/diar_one_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar

python diarize.py --model pyannote/speaker-diarization-community-1 --out_dir out/community1_one --limit 1
python eval_der.py --hyp_dir out/community1_one
