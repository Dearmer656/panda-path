#!/bin/bash
# PAT-345: overlap evals inside an own running job. usage: evq_worker.sh QUEUE GPU  (takes lines atomically via flock)
cd /project/nlp-work5/hongyu-s/state_path_attn/panda; Q=$1; G=$2
export TRITON_CACHE_DIR=/project/nlp-work5/hongyu-s/.cache/triton TORCHINDUCTOR_CACHE_DIR=/project/nlp-work5/hongyu-s/.cache/inductor P336_LIE_RANK=4
while true; do
  line=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q")
  [ -z "$line" ] && break
  set -- $line
  P318_LOAD_SEED=99 P318_CTX=$3 P318_EVAL_SCRIPT=pat318/evaluate_wrap.py bash pat318/eval.sh $1 ${2}_ls99_ctx$3 $G > pat345/logs/ov_${2}_ctx$3.txt 2>&1
  echo "$(date +%H:%M) done $2 ctx$3 rc=$?"
done
