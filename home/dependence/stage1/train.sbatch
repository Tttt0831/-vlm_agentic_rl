#!/bin/bash
#SBATCH -J s1_train
#SBATCH -p cluster02
#SBATCH --gres=gpu:6000ada:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 第 1 阶段训练（LLaVA-OV-7B LoRA）。环境变量：METHOD（b1/b2/dep）、TAG、EXTRA（额外参数，如 --epochs 1 --limit 16）、NPROC（卡数，默认 2）。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton DECORD_EOF_RETRY_MAX=40960 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
METHOD=${METHOD:?}; TAG=${TAG:-$METHOD}; NPROC=${NPROC:-2}
D=/projects/haiqian001/vlm_agentic_rl/dependence
OUT=$D/stage1_runs/$TAG
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
nvidia-smi --query-gpu=name,memory.total --format=csv
( while true; do echo "=== $(date -u +%H:%M:%S) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') RSS=$(ps -u $USER -o rss= | awk '{s+=$1} END {printf "%.1fGB", s/1048576}')"; sleep 60; done ) > /projects/haiqian001/vlm_agentic_rl/logs/s1_mem_${SLURM_JOB_ID}.log 2>&1 &
MPID=$!; trap 'kill $MPID 2>/dev/null || true' EXIT
date
torchrun --standalone --nproc_per_node=$NPROC stage1/train_dep.py --method $METHOD \
  --train $D/data/stage1_train_mc_hard.json --train_prior $D/results/stage1_train/novideo/1_0.partial.jsonl \
  --val $D/data/stage1_val_mc_hard.json --out $OUT ${EXTRA:-}
date; ls $OUT
