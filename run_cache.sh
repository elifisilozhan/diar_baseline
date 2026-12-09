#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p gpu2dq
#SBATCH -J diar_cache
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH -o logs/diar_cache_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1
cd $HOME/diar

for SPLIT in val test; do
    if [ $SPLIT = val ]; then A=data/ava-avd-val/audio; R=data/ava-avd-val/rttm
    else A=data/ava-avd-test/audio/test; R=data/ava-avd-test/rttm/test; fi
    echo "========== $SPLIT =========="
    python cache_features.py --audio_dir $A --out_dir cache/3.1/$SPLIT
    python eval_der.py --hyp_dir cache/3.1/$SPLIT/rttm --ref_dir $R 2>/dev/null | grep TOPLAM
done
