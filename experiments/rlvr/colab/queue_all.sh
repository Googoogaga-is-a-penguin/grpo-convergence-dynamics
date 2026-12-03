#!/bin/bash
# Unified queue for whichever GPU session is alive (quota: 1 GPU at a time).
# MLP sweep runs in background on CPU; LLM runs in foreground on GPU.
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -f /content/work/out/QUEUE_DONE
cd /content/work/code/rlvr || { echo "code dir missing"; exit 1; }
echo "=== queue start $(date) ==="

# ---- background: MLP sweep (CPU-bound, no GPU)
if ! pgrep -f run_sweep.py >/dev/null; then
    (cd synth && nohup python3 run_sweep.py manifest.txt \
        /content/work/out/synth --par 1 --skip-done \
        > /content/work/out/sweep.log 2>&1 &)
    echo "[queue] MLP sweep launched bg"
fi

M2=Qwen/Qwen3.5-2B
M08=Qwen/Qwen3.5-0.8B

run() {  # model exp arm mu B G steps maxnew dtype tag
    local M=$1 exp=$2 arm=$3 mu=$4 B=$5 G=$6 steps=$7 maxn=$8 dtype=$9 tag=${10}
    python3 llm/train_llm.py --exp "$exp" --arm "$arm" --model "$M" \
      --dtype "$dtype" --lora_r 16 --mu "$mu" --B "$B" --G "$G" \
      --steps "$steps" --lr 1e-5 --max_new "$maxn" --eval_every 30 \
      --eval_n 3 --eval_G 4 --eval_max_new 64 --ckpt_every 50 \
      --seed 0 --out "/content/work/out/${tag}" --resume
}

# ---- Exp 1 seed=0 (2B, bf16 + conv-fp32 patch): core 3 arms + safe ctrl
for arm in perprompt drgrpo globalstd; do
  run $M2 exp1 $arm 0.5,0.3,0.2 2 8 120 128 bf16 "e1_s0_${arm}"
done
run $M2 exp1 perprompt 0.2,0.2,0.6 2 8 120 128 bf16 e1safe_s0_perprompt

# ---- Exp 2 seed=0 (2B): minority ratios x (perprompt, drgrpo) then globalstd
for r in 0.05 0.10 0.25; do
  mu=$(python3 -c "print(f'{1-$r},{$r}')")
  for arm in perprompt drgrpo; do
    run $M2 exp2 "$arm" "$mu" 4 8 100 128 bf16 "e2a_s0_${arm}_r${r}"
  done
done
for r in 0.05 0.10; do
  mu=$(python3 -c "print(f'{1-$r},{$r}')")
  run $M2 exp2 globalstd "$mu" 4 8 100 128 bf16 "e2a_s0_globalstd_r${r}"
done

touch /content/work/out/QUEUE_DONE
echo "=== queue done $(date) ==="
