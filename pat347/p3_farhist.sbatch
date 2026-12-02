#!/bin/bash
# PAT-347 P3 far-history eval. usage: sbatch pat347/p3_farhist.sbatch CKPT_DIR NAME
#SBATCH --job-name=p347fh
#SBATCH --output=pat347/out/fh_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=elm11,elm12,elm13,elm14,elm15,elm21,elm22,elm23,elm24,elm25,elm26,elm41,elm42,elm53,elm54,elm55,elm65,elm74
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
cd /project/nlp-work5/hongyu-s/state_path_attn/panda
export WANDB_MODE=disabled PYTHONWARNINGS=ignore TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
echo "commit $(git rev-parse --short HEAD) ckpt $1 host $(hostname)"
.venv/bin/python -u pat347/p3_farhist.py $1 $2 0
