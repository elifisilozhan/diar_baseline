#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p a100q
#SBATCH -J diar_trace
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH -o logs/diar_trace_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar

python trace_clustering.py --out_dir analysis/trace_3.1
python eval_der.py --hyp_dir analysis/trace_3.1/rttm | tail -n 3
