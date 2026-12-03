#!/bin/bash
# PAT-347 candidate C (system identification). usage: sbatch pat347/sc.sbatch SYSTEM
#SBATCH --job-name=p347sc
#SBATCH --output=pat347/out/sc_%x_%j.txt
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/panda
echo "commit $(git rev-parse --short HEAD) system $1 host $(hostname) $(date)"
/home/is/hongyu-s/miniconda3/bin/python3 -u pat347/sc_sysid.py $1 pat347/out/sc
