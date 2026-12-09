#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p a100x4q
#SBATCH -J asd_film
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH -o /ari/users/eozhan/diar/logs/asd_film_%j.out

set -e
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd $HOME/LR-ASD
mkdir -p clips
FILM=4ZpjKfu6Cl8
for c in 01 02 03; do
  clip=${FILM}_c_$c
  off=$(awk -v k=$clip '$1==k {print $2}' $HOME/diar/offsets.tsv)
  dur=$(awk -v k=$clip '$1==k {print $7}' $HOME/diar/offsets.tsv)
  echo "===== $clip  start $off s  duration $dur s ====="
  ffmpeg -nostdin -y -loglevel error -ss $off -i $HOME/diar/videos/$FILM.mkv -t $dur \
         -c:v libx264 -c:a aac clips/$clip.mp4
  python Columbia_test.py --videoName $clip --videoFolder clips
  rm -rf clips/$clip/pyframes clips/$clip/pycrop
done
du -sh clips/*
