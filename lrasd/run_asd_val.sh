#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p a100x4q
#SBATCH -J asd_val
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-5
#SBATCH -o /ari/users/eozhan/diar/logs/asd_val_%A_%a.out
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd $HOME/LR-ASD
OUT=results_val; mkdir -p $OUT
N=${SLURM_ARRAY_TASK_COUNT:-1}
ls clips_val/*.mp4 | sort | awk -v n=$N -v i=${SLURM_ARRAY_TASK_ID:-0} '(NR-1)%n==i' | head -n ${MAXN:-1000} | while read v; do
  c=$(basename $v .mp4)
  [ -s $OUT/$c/scores.pckl ] && { echo "$c zaten var"; continue; }
  t0=$(date +%s)
  if python Columbia_test.py --videoName $c --videoFolder clips_val < /dev/null; then
    mkdir -p $OUT/$c && cp clips_val/$c/pywork/*.pckl $OUT/$c/
    echo "$c bitti $(( $(date +%s)-t0 )) s"
  else
    echo "$c HATA"
  fi
  rm -rf clips_val/$c
done
echo "disk: $(du -sh $HOME | cut -f1)"
