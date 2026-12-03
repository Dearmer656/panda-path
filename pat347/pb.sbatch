#!/bin/bash
# PAT-347 candidate B (real recordings). usage: sbatch pat347/pb.sbatch DATASET [SPLIT]
#SBATCH --job-name=p347pb
#SBATCH --output=pat347/out/pb_%x_%j.txt
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/panda
echo "commit $(git rev-parse --short HEAD) args $* host $(hostname) $(date)"
.venv/bin/python -u pat347/pb_real.py $1 pat347/out/pb_$1_${2:-val}.csv ${2:-val}
