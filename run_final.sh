#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p gpu2dq
#SBATCH -J diar_final
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH -o logs/diar_final_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar

echo "===== TEST thr=0.75 mcs=10 ====="
python recluster.py --cache_dir cache/3.1/test --out_dir out/reclust/test_thr0.75_mcs10 --threshold 0.75 --min_cluster_size 10
python eval_der.py --hyp_dir out/reclust/test_thr0.75_mcs10 --ref_dir data/ava-avd-test/rttm/test 2>/dev/null | tail -n 25

echo "===== VAL sweep constrained ====="
python sweep.py --cache_dir cache/3.1/val --ref_dir data/ava-avd-val/rttm \
    --out_csv analysis/sweep_3.1/val_grid_constrained.csv --constrained
