#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p core40q,cpu2dq
#SBATCH -J vis_val
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 40
#SBATCH --time=01:00:00
#SBATCH -o /ari/users/eozhan/diar/logs/vis_val_%j.out
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd $HOME/diar
python lrasd/face_embed.py --clips_dir $HOME/LR-ASD/clips_val --asd_dir $HOME/LR-ASD/results_val \
       --out_dir $HOME/LR-ASD/face_emb_val --workers 20 2>&1 | grep -v -i warn | tail -3
python lrasd/visual_diar.py --asd_dir $HOME/LR-ASD/results_val --emb_dir $HOME/LR-ASD/face_emb_val \
       --ref_dir data/ava-avd-val/rttm --out_dir out/visual_only_val \
       --thresholds 0.35,0.40,0.45,0.50,0.55,0.60 2>&1 | grep -v -i warn
python lrasd/asd_baseline.py --asd_dir $HOME/LR-ASD/results_val --ref_dir data/ava-avd-val/rttm \
       --hyp_dir cache/3.1/val/rttm --out_dir out/asd_fusion_val 2>&1 | grep -v -i warn
