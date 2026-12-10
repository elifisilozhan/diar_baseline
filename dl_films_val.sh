#!/bin/bash
# Sadece indirir. Kullanim: ./dl_films.sh 5  -> klipleri eksik olan en fazla 5 film
cd $HOME/diar
N=${1:-5}; OUT=$HOME/LR-ASD/clips_val
LIST=leak/ava_file_names_trainval_v2.1.txt
S3=https://s3.amazonaws.com/ava-dataset/trainval
n=0
for film in $(awk 'NR>1 {c=$1; sub(/_c_[0-9]+$/, "", c); print c}' offsets_val.tsv | sort -u); do
  [ $n -ge $N ] && break
  need=0
  for c in $(awk -v f="$film" 'NR>1 && index($1, f "_c_")==1 {print $1}' offsets_val.tsv); do
    [ -s $OUT/$c.mp4 ] || need=1
  done
  [ $need = 0 ] && continue
  if [ -n "$(ls videos/$film.mkv videos/$film.mp4 videos/$film.webm 2>/dev/null)" ]; then
    echo "$film zaten indirilmis"; n=$((n+1)); continue
  fi
  for f in $(grep -m1 "^$film\." $LIST) $film.mkv $film.mp4 $film.webm; do
    if wget -q -O videos/$f $S3/$f; then echo "$film indirildi: $f"; n=$((n+1)); break
    else rm -f videos/$f; fi
  done
done
du -sh videos
