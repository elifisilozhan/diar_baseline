#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p defq,cpu2dq,core40q
#SBATCH -J cut_val
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --time=02:00:00
#SBATCH -o /ari/users/eozhan/diar/logs/cut_%j.out

source $HOME/miniforge3/bin/activate diar
cd $HOME/diar
OUT=$HOME/LR-ASD/clips_val
for v in videos/*.mkv videos/*.mp4 videos/*.webm; do
  [ -e "$v" ] || continue
  film=$(basename "$v"); film=${film%.*}
  for c in $(awk -v f="$film" 'NR>1 && index($1, f "_c_")==1 {print $1}' offsets_val.tsv); do
    [ -s $OUT/$c.mp4 ] && continue
    off=$(awk -v k=$c '$1==k {print $2}' offsets_val.tsv)
    dur=$(awk -v k=$c '$1==k {print $7}' offsets_val.tsv)
    ffmpeg -nostdin -y -loglevel error -ss $off -i "$v" -t $dur \
      -c:v libx264 -preset veryfast -threads 8 -c:a aac $OUT/$c.mp4 || rm -f $OUT/$c.mp4
    echo "$c $(du -h $OUT/$c.mp4 2>/dev/null | cut -f1)"
  done
  rm -f "$v"
done
echo "Toplam klip: $(ls $OUT/*.mp4 | wc -l)"
