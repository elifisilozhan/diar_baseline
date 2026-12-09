#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p gpu2dq
#SBATCH -J diar_avg
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o logs/diar_avg_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar

python sweep.py --cache_dir cache/3.1/val --ref_dir data/ava-avd-val/rttm \
    --out_csv analysis/sweep_3.1/val_grid_average.csv --method average
