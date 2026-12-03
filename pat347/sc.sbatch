#!/bin/bash
# PAT-347 candidate C (system identification). usage: sbatch pat347/sc.sbatch SYSTEM
#SBATCH --job-name=p347sc
#SBATCH --output=pat347/out/sc_%x_%j.txt
#SBATCH --cpus-per-task=8
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/panda
echo "commit $(git rev-parse --short HEAD) system $1 host $(hostname) $(date)"
/home/is/hongyu-s/miniconda3/bin/python3 -u pat347/sc_sysid.py $1 pat347/out/sc
