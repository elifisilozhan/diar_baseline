#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p gpu2dq
#SBATCH -J diar_avgtest
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH -o logs/diar_avgtest_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar

OUT=out/reclust/test_avg_thr0.60_mcs10
python recluster.py --cache_dir cache/3.1/test --out_dir $OUT --method average --threshold 0.60 --min_cluster_size 10
for c in 0.0 0.25; do python eval_der.py --hyp_dir $OUT --collar $c 2>/dev/null | grep TOPLAM; done
python bootstrap_der.py --a out/reclust/test_default --b $OUT 2>/dev/null
