#!/bin/bash
# PRO 6000 full experiment queue aligned with EXPERIMENT_PLAN.md & FIX_PLAN.md.
# Resumable + skip-done. STOP file at $ROOT/STOP halts after current run.
set -u
ROOT=/root/autodl-tmp
OUT=$ROOT/out
CODE=$ROOT/rlvr/llm
M08=$ROOT/models/Qwen3.5-0.8B
M2=$ROOT/models/Qwen3.5-2B
M4=$ROOT/models/Qwen3.5-4B
mkdir -p "$OUT"
cd "$CODE" || exit 1
source "$ROOT/env.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
STOP=$ROOT/STOP

run() {
  local name=$1; shift
  local d="$OUT/$name"
  if [ -f "$d/RUN_DONE" ]; then echo "[skip done] $name"; return 0; fi
  mkdir -p "$d"
  echo "=== [$(date +%H:%M:%S)] START $name"
  python train_llm.py --out "$d" --resume "$@" >> "$d/train.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    touch "$d/RUN_DONE"
    echo "=== [$(date +%H:%M:%S)] DONE $name"
  else
    echo "=== [$(date +%H:%M:%S)] FAIL($rc) $name"
  fi
  [ -f "$STOP" ] && { echo "STOP requested"; exit 0; }
}

E1="--exp exp1 --model $M2 --lora_r 16 --B 4 --G 8 --steps 120 --lr 1e-5 --max_new 160 --eval_every 20 --eval_n 4 --eval_G 6 --eval_max_new 160 --ckpt_every 40 --dtype bf16 --seq_chunk 4"
E2="--exp exp2 --model $M2 --lora_r 16 --B 4 --G 8 --steps 100 --lr 1e-5 --max_new 128 --eval_every 25 --eval_n 4 --eval_G 6 --eval_max_new 128 --ckpt_every 50 --dtype bf16 --seq_chunk 4"
mu008=$(python -c "r=0.08;print(f'{1/(1+r):.4f},{r/(1+r):.4f}')")

# ---------------- Phase 0: seed=0 core (Exp1 + Exp2a + warm-start) ----------------
for arm in perprompt drgrpo globalstd hybrid; do
  run e1_s0_${arm} $E1 --arm $arm --mu 0.5,0.3,0.2 --seed 0
done
for arm in perprompt drgrpo; do
  run e1safe_s0_${arm} $E1 --arm $arm --mu 0.2,0.2,0.6 --seed 0
done

for r in 0.05 0.10 0.25; do
  mu=$(python -c "r=$r;print(f'{1/(1+r):.4f},{r/(1+r):.4f}')")
  for arm in perprompt drgrpo globalstd; do
    run e2a_s0_${arm}_r${r} $E2 --arm $arm --mu $mu --seed 0
  done
done

for arm in perprompt drgrpo; do
  run e2warm_s0_${arm} $E2 --warm_arm drgrpo --warm_steps 40 --steps 80 --arm $arm --mu $mu008 --seed 0
done

# ---------------- Phase 1: Exp4 (6 seeds AdamW + 3 seeds SGD) ----------------
for s in 0 1 2 3 4 5; do
  for G in 4 16; do
    sc=4; [ $G -ge 16 ] && sc=2
    for arm in perprompt popema; do
      run e4_G${G}_${arm}_adamw_s${s} --exp exp4 --model $M2 --lora_r 16 --B 4 --G $G --steps 120 --lr 1e-5 --opt adamw --max_new 64 --eval_every 30 --eval_n 4 --eval_G 4 --eval_max_new 64 --ckpt_every 60 --dtype bf16 --seq_chunk $sc --arm $arm --mu 0.5,0.5 --seed $s
    done
  done
done
for s in 0 1 2; do
  for G in 4 16; do
    sc=4; [ $G -ge 16 ] && sc=2
    for arm in perprompt popema; do
      run e4_G${G}_${arm}_sgd_s${s} --exp exp4 --model $M2 --lora_r 16 --B 4 --G $G --steps 120 --lr 1e-3 --opt sgd --max_new 64 --eval_every 30 --eval_n 4 --eval_G 4 --eval_max_new 64 --ckpt_every 60 --dtype bf16 --seq_chunk $sc --arm $arm --mu 0.5,0.5 --seed $s
    done
  done
done

# ---------------- Phase 2: Exp2b G-sweep (ratio 0.08, 3 seeds) ----------------
for s in 0 1 2; do
  for G in 4 8 16 32; do
    sc=4; [ $G -ge 16 ] && sc=2
    for arm in perprompt drgrpo; do
      run e2b_G${G}_${arm}_s${s} --exp exp2 --model $M2 --lora_r 16 --B 4 --G $G --steps 100 --lr 1e-5 --max_new 128 --eval_every 25 --eval_n 4 --eval_G 6 --eval_max_new 128 --ckpt_every 50 --dtype bf16 --seq_chunk $sc --arm $arm --mu $mu008 --seed $s
    done
  done
done

# ---------------- Phase 3: Exp1 & Exp2a seeds 1,2 ----------------
for s in 1 2; do
  for arm in perprompt drgrpo globalstd hybrid; do
    run e1_s${s}_${arm} $E1 --arm $arm --mu 0.5,0.3,0.2 --seed $s
  done
  for r in 0.05 0.10 0.25; do
    mu=$(python -c "r=$r;print(f'{1/(1+r):.4f},{r/(1+r):.4f}')")
    for arm in perprompt drgrpo globalstd; do
      run e2a_s${s}_${arm}_r${r} $E2 --arm $arm --mu $mu --seed $s
    done
  done
done

# ---------------- Phase 4: Exp3 smoothing kernel on 0.8B (3 seeds) ----------------
for s in 0 1 2; do
  for G in 4 16; do
    sc=4; [ $G -ge 16 ] && sc=2
    for k in 1 2; do
      for d in 1e-1 3e-2 1e-2 3e-3 1e-3 1e-4; do
        run e3_08B_k${k}_d${d}_G${G}_s${s} --exp exp1 --model $M08 --lora_r 16 --B 4 --G $G --steps 60 --lr 1e-5 --max_new 128 --eval_every 30 --eval_n 4 --eval_G 4 --eval_max_new 128 --ckpt_every 60 --dtype bf16 --seq_chunk $sc --arm perprompt --kernel $k --delta $d --mu 0.5,0.3,0.2 --seed $s
      done
    done
  done
done

# ---------------- Phase 5: Tier 3 (4B LoRA + 2B Full-FT) ----------------
if [ -f "$M4/tokenizer.json" ]; then
  for s in 0 1; do
    run e2_4B_perprompt_s${s} --exp exp2 --model $M4 --lora_r 16 --B 2 --G 8 --steps 100 --lr 1e-5 --max_new 128 --eval_every 25 --eval_n 4 --eval_G 6 --eval_max_new 128 --ckpt_every 50 --dtype bf16 --seq_chunk 2 --arm perprompt --mu $mu008 --seed $s
    run e2_4B_drgrpo_s${s}    --exp exp2 --model $M4 --lora_r 16 --B 2 --G 8 --steps 100 --lr 1e-5 --max_new 128 --eval_every 25 --eval_n 4 --eval_G 6 --eval_max_new 128 --ckpt_every 50 --dtype bf16 --seq_chunk 2 --arm drgrpo    --mu $mu008 --seed $s
    run e1_4B_perprompt_s${s} --exp exp1 --model $M4 --lora_r 32 --B 3 --G 8 --steps 120 --lr 1e-5 --max_new 160 --eval_every 30 --eval_n 4 --eval_G 6 --eval_max_new 160 --ckpt_every 40 --dtype bf16 --seq_chunk 2 --arm perprompt --mu 0.5,0.3,0.2 --seed $s
    run e1_4B_drgrpo_s${s}    --exp exp1 --model $M4 --lora_r 32 --B 3 --G 8 --steps 120 --lr 1e-5 --max_new 160 --eval_every 30 --eval_n 4 --eval_G 6 --eval_max_new 160 --ckpt_every 40 --dtype bf16 --seq_chunk 2 --arm drgrpo    --mu 0.5,0.3,0.2 --seed $s
  done
else
  echo "[warn] 4B model not complete yet, skipping 4B runs"
fi

for arm in perprompt drgrpo; do
  run e2_2Bfull_${arm}_s0 --exp exp2 --model $M2 --full_ft --B 4 --G 8 --steps 80 --lr 2e-6 --max_new 128 --eval_every 20 --eval_n 4 --eval_G 6 --eval_max_new 128 --ckpt_every 999 --dtype bf16 --seq_chunk 2 --arm $arm --mu $mu008 --seed 0
  rm -f "$OUT/e2_2Bfull_${arm}_s0/ckpt_latest.pt"
done

touch "$ROOT/QUEUE_DONE"
echo "=== QUEUE DONE $(date) ==="
