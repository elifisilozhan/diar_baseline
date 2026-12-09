#!/bin/bash
# For every AVA-AVD test film: download it, find the clip offsets, delete the video.
cd $HOME/diar
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
NAMES=leak/ava_file_names_trainval_v2.1.txt
[ -s $NAMES ] || wget -q -O $NAMES https://s3.amazonaws.com/ava-dataset/annotations/ava_file_names_trainval_v2.1.txt
for id in $(ls data/ava-avd-val/rttm | sed 's/_c_0[0-9]\.rttm$//' | sort -u); do
  if grep -q "^${id}_c_" offsets_val.tsv 2>/dev/null; then echo "$id: already done"; continue; fi
  fname=$(grep "^${id}\." $NAMES | head -n 1)
  if [ -z "$fname" ]; then echo "$id: not in AVA file list"; continue; fi
  echo "$id: downloading $fname"
  if ! wget -q -O videos/$fname https://s3.amazonaws.com/ava-dataset/trainval/$fname; then
    echo "$id: download failed"; rm -f videos/$fname; continue
  fi
  python align_offsets.py --video videos/$fname --clips_dir data/ava-avd-val/audio --out offsets_val.tsv
  [ "$id" = "4ZpjKfu6Cl8" ] || rm -f videos/$fname
done
echo "ALL DONE"
