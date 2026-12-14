#!/bin/bash
#SBATCH -J s1_filter
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=12:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 第 1 阶段：B0 给训练题在 null/only/pos/same/hard/hard8 下打分，用于筛题（见 stage1/AUDIT_hardneg_2026-12-01.md）。只推理。
# 先 4 题小测试，再两卡各跑一半视频；支持断点续跑。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
D=/projects/haiqian001/vlm_agentic_rl/dependence; R=$D/results/stage1_filter; LOGD=/projects/haiqian001/vlm_agentic_rl/logs
mkdir -p $R
nvidia-smi --query-gpu=name,memory.total --format=csv; date
python stage1/filter_b0.py --anno $D/data/stage1_train_mc_hard.json --out $R/smoke.jsonl --limit 4
n=$(wc -l < $R/smoke.jsonl); echo "smoke rows=$n"; head -c 600 $R/smoke.jsonl; echo
[ "$n" -ge 4 ] || { echo "SMOKE FAILED"; exit 1; }
for c in 0 1; do
  CUDA_VISIBLE_DEVICES=$c python stage1/filter_b0.py --anno $D/data/stage1_train_mc_hard.json --out $R/train_2_$c.jsonl --num_chunks 2 --chunk_idx $c > $LOGD/s1_filter_${SLURM_JOB_ID}_c$c.log 2>&1 &
done
wait
date; wc -l $R/train_2_*.jsonl
