#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p a100x4q
#SBATCH -J trace_avg
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH -o /ari/users/eozhan/diar/logs/trace_avg_%j.out

source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar
python trace_clustering.py --out_dir analysis/trace_avg \
       --method average --threshold 0.60 --min_cluster_size 10
