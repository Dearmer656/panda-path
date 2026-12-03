#!/bin/bash
# PAT-347 candidate A (partial observation). usage: sbatch pat347/pa.sbatch retr|panda
#SBATCH --job-name=p347pa
#SBATCH --output=pat347/out/pa_%x_%j.txt
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/panda
export WANDB_MODE=disabled PYTHONWARNINGS=ignore TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
echo "commit $(git rev-parse --short HEAD) mode $1 host $(hostname) $(date)"
case $1 in
  retr)  .venv/bin/python -u pat347/pa_partial.py pat347/out/pa_retr_${2:-val}.csv ${2:-val} ;;
  panda) .venv/bin/python -u pat347/pa_panda.py pat347/out/pa_panda_${2:-val}.csv 0 ${2:-val} ;;
esac
