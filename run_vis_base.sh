#!/bin/bash
#SBATCH -A kaigbd
#SBATCH -p core40q,cpu2dq
#SBATCH -J vis_base
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 40
#SBATCH --time=01:00:00
#SBATCH -o /ari/users/eozhan/diar/logs/vis_base_%j.out
source $HOME/miniforge3/bin/activate diar
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd $HOME/diar
python lrasd/face_embed.py --workers 20 2>&1 | grep -v -i warn
python lrasd/visual_diar.py 2>&1 | grep -v -i warn
python lrasd/visual_diar.py --collar 0.25 --out_dir $HOME/diar/out/visual_only_c025 2>&1 | grep -v -i warn | tail -7
