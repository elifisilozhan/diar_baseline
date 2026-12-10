#!/bin/bash
# Validation kliplerini sirayla indirip keser, bozuklari siler, bitince LR-ASD'yi gonderir.
# Login node'da arka planda: nohup ./prep_val_all.sh > logs/prep_val.log 2>&1 &
cd $HOME/diar
CL=$HOME/LR-ASD/clips_val
total=$(tail -n +2 offsets_val.tsv | wc -l)

check() {   # beklenen sureden 0.5 s'den fazla farkli klipleri sil (yeniden kesilsinler)
  awk 'NR>1{print $1, $7}' offsets_val.tsv | while read c d; do
    f=$CL/$c.mp4; [ -e $f ] || continue
    r=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $f 2>/dev/null)
    if awk -v d=$d -v r="${r:-0}" 'BEGIN{x=r-d; if(x<0)x=-x; exit !(x>0.5)}'; then
      echo "BOZUK, siliniyor: $c (beklenen $d, gercek ${r:-yok})"; rm -f $f
    fi
  done
}

while squeue -u $USER -h -n cut_val | grep -q .; do
  echo "$(date +%H:%M) onceki kesme isi bekleniyor"; sleep 60
done

for tur in 1 2 3 4 5 6 7 8; do
  check
  n=$(ls $CL/*.mp4 2>/dev/null | wc -l)
  echo "$(date +%H:%M) tur $tur: $n / $total klip"
  [ $n -ge $total ] && break
  ./dl_films_val.sh 5
  sbatch --wait -p core40q,cpu2dq run_cut_val.sh
done

check
n=$(ls $CL/*.mp4 2>/dev/null | wc -l)
echo "$(date +%H:%M) SON: $n / $total klip"
if [ $n -ge $total ]; then
  cd $HOME/LR-ASD && sbatch -p gpu2dq,a100x4q run_asd_val.sh && echo "LR-ASD validation isi gonderildi"
else
  echo "Eksik klip var, LR-ASD gonderilmedi"
fi
