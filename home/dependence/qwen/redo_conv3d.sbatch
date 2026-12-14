#!/bin/bash
#SBATCH -J qwen_redo
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:1
#SBATCH --mem=22G
#SBATCH --time=02:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 用 Linear 版重算修复前（Conv3d 版）算的 QAEgo4D 66 题（这些视频的行已移到 conv3d_backup/，续跑逻辑会补上）。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache TOKENIZERS_PARALLELISM=false
Q=/home/haiqian001/vlm_agentic_rl/dependence/qwen; D=/projects/haiqian001/vlm_agentic_rl/dependence; R=$D/results/qwen8b_gate
for c in 0 1; do /projects/haiqian001/envs/cc_train/bin/python $Q/qwen_gate.py --dataset qaego4d --anno $D/data/qaego4d_test_mc_v1.json --out $R/qaego4d_2_$c.jsonl --num_chunks 2 --chunk_idx $c; done
wc -l $R/qaego4d_2_*.jsonl
