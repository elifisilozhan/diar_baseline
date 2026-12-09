#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p gpu2dq
#SBATCH -J asd_demo
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH -o /ari/users/eozhan/diar/logs/asd_demo_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd $HOME/LR-ASD
for v in song lost; do
  echo "===== $v ====="
  python Columbia_test.py --videoName $v --videoFolder demo
done
ls -lh demo/*/pyavi/
