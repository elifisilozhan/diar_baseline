#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p gpu2dq
#SBATCH -J diar_reclust
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH -o logs/diar_reclust_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar

python recluster.py --cache_dir cache/3.1/test --out_dir out/reclust/test_default
python eval_der.py --hyp_dir out/reclust/test_default --ref_dir data/ava-avd-test/rttm/test 2>/dev/null | grep TOPLAM
