#!/bin/bash
# Her test filmi icin: indir, 3 klibi kes, filmi sil.
cd $HOME/diar
OUT=$HOME/LR-ASD/clips
mkdir -p $OUT videos logs
LIST=leak/ava_file_names_trainval_v2.1.txt
S3=https://s3.amazonaws.com/ava-dataset/trainval

films=$(awk 'NR>1 {c=$1; sub(/_c_[0-9]+$/, "", c); print c}' offsets.tsv | sort -u)
for film in $films; do
  clips=$(awk -v f="$film" 'NR>1 && index($1, f "_c_")==1 {print $1}' offsets.tsv)
  need=0
  for c in $clips; do [ -s $OUT/$c.mp4 ] || need=1; done
  if [ $need = 0 ]; then echo "== $film: klipler zaten var"; continue; fi

  echo "== $film: indiriliyor"
  got=""
  for f in $(grep -m1 "^$film\." $LIST) $film.mkv $film.mp4 $film.webm; do
    if wget -q -O videos/$f $S3/$f; then got=$f; break; else rm -f videos/$f; fi
  done
  if [ -z "$got" ]; then echo "   HATA: $film indirilemedi"; continue; fi

  for c in $clips; do
    [ -s $OUT/$c.mp4 ] && continue
    off=$(awk -v k=$c '$1==k {print $2}' offsets.tsv)
    dur=$(awk -v k=$c '$1==k {print $7}' offsets.tsv)
    nice -n 19 ffmpeg -nostdin -y -loglevel error -ss $off -i videos/$got -t $dur \
      -c:v libx264 -preset veryfast -threads 2 -c:a aac $OUT/$c.mp4 || rm -f $OUT/$c.mp4
    echo "   $c  baslangic $off s  sure $dur s  $(du -h $OUT/$c.mp4 2>/dev/null | cut -f1)"
  done
  [ "$film" != "4ZpjKfu6Cl8" ] && rm -f videos/$got
done
echo "== BITTI: $(ls $OUT/*.mp4 | wc -l) klip"
du -sh $OUT
