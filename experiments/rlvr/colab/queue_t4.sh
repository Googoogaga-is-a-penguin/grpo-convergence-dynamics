#!/bin/bash
# T4 queue (session rltrain): MLP sweep then 0.8B exp3 kernel ablation.
# Runs on the VM under nohup via train_loop.sh.
set -u
cd /content/work/code/rlvr/synth || { echo "code dir missing"; exit 1; }
rm -f /content/work/out/QUEUE_DONE
echo "=== T4 queue start $(date) ==="
python3 run_sweep.py manifest.txt /content/work/out/synth --par 2 --skip-done
echo "=== MLP sweep done $(date) ==="
cd /content/work/code/rlvr/llm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=Qwen/Qwen3.5-0.8B
for k in 1 2; do
  for d in 1e-1 3e-2 1e-2 3e-3 1e-3; do
    python3 train_llm.py --exp exp2 --arm perprompt --kernel $k --delta $d \
      --model $M --dtype fp32 --lora_r 16 --mu 0.5,0.5 --B 4 --G 8 \
      --steps 60 --lr 5e-6 --max_new 96 --eval_every 30 --eval_n 4 \
      --eval_G 4 --eval_max_new 96 --seed 0 \
      --out /content/work/out/exp3ll_k${k}_d${d} --resume
  done
done
touch /content/work/out/QUEUE_DONE
echo "=== T4 queue done $(date) ==="
