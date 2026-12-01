#!/bin/bash
# PAT-345: submit ls99 evals (ctx 512/1024/2048) of p339_nope1_path_norm checkpoints 5k/10k/20k as soon as each is fully saved.
cd /project/nlp-work5/hongyu-s/state_path_attn/panda
for s in 5000 10000 20000; do
  until ck=$(ls -d pat318/ckpt/p339_nope1_path_norm_s99_st100000-*/checkpoint-$s 2>/dev/null | tail -1) && [ -f $ck/trainer_state.json ] && [ -f $ck/model.safetensors ]; do sleep 120; done
  sleep 120; n=$((s / 1000))k
  for c in 512 1024 2048; do echo "$s ctx$c $(sbatch --parsable --gres=gpu:a100-80:1 pat342/ev1.sbatch $ck p345_pathnorm_$n $c)"; done
done
