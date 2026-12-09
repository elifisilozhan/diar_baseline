#!/bin/bash
# Retry validation films missing from the AVA list, plus one film whose clip was not found.
cd $HOME/diar
source $HOME/miniforge3/bin/activate diar
grep -v "^tjqCzVjojCo_" offsets_val.tsv > offsets_val.tmp && mv offsets_val.tmp offsets_val.tsv
for id in 2XeFK-DTSZk iK4Y-JKRRAc uPJPNPbWMFk tjqCzVjojCo; do
  found=no
  for ext in mkv mp4 webm; do
    code=$(curl -s -o /dev/null -w "%{http_code}" -I https://s3.amazonaws.com/ava-dataset/trainval/$id.$ext)
    if [ "$code" = 200 ]; then
      found=yes
      echo "$id: downloading $id.$ext"
      wget -q -O videos/$id.$ext https://s3.amazonaws.com/ava-dataset/trainval/$id.$ext
      python align_offsets.py --video videos/$id.$ext --clips_dir data/ava-avd-val/audio \
          --out offsets_val.tsv --search_after_s 400
      rm -f videos/$id.$ext
      break
    fi
  done
  [ $found = no ] && echo "$id: not on server"
done
echo "ALL DONE"
