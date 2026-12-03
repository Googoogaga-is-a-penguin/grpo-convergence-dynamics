#!/bin/bash
# L4 queue (session rltrain2): Stage-1b seed=0 official runs on Qwen3.5-2B.
# Budget-tuned for reference (non-fused) kernels: 32 samples/step.
set -u
cd /content/work/code/rlvr/llm || { echo "code dir missing"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=Qwen/Qwen3.5-2B
rm -f /content/work/out/QUEUE_DONE
echo "=== L4 queue start $(date) ==="
run() {  # run exp arm mu B G steps maxnew tag
    local exp=$1 arm=$2 mu=$3 B=$4 G=$5 steps=$6 maxn=$7 tag=$8
    python3 train_llm.py --exp "$exp" --arm "$arm" --model "$M" --dtype bf16 \
      --lora_r 16 --mu "$mu" --B "$B" --G "$G" --steps "$steps" --lr 1e-5 \
      --max_new "$maxn" --eval_every 10 --eval_n 6 --eval_G 8 \
      --eval_max_new "$maxn" --ckpt_every 25 --seed 0 \
      --out "/content/work/out/${tag}" --resume
}
# --- Exp 1: anti-learning region mu=(0.5,0.3,0.2), 4 arms + safe-region ctrl
run exp1 perprompt 0.5,0.3,0.2 4 8 200 160 e1_s0_perprompt
run exp1 drgrpo    0.5,0.3,0.2 4 8 200 160 e1_s0_drgrpo
run exp1 globalstd 0.5,0.3,0.2 4 8 200 160 e1_s0_globalstd
run exp1 hybrid    0.5,0.3,0.2 4 8 200 160 e1_s0_hybrid
run exp1 perprompt 0.2,0.2,0.6 4 8 200 160 e1safe_s0_perprompt
run exp1 drgrpo    0.2,0.2,0.6 4 8 200 160 e1safe_s0_drgrpo
# --- Exp 2: binary minority collapse, G=8, three ratios x 3 arms
for r in 0.05 0.10 0.25; do
  mu=$(python3 -c "print(f'{1-$r},{$r}')")
  for arm in perprompt drgrpo globalstd; do
    run exp2 "$arm" "$mu" 6 8 150 128 "e2a_s0_${arm}_r${r}"
  done
done
touch /content/work/out/QUEUE_DONE
echo "=== L4 queue done $(date) ==="
