#!/bin/bash
#SBATCH -J dep_ctrl
#SBATCH -p cluster02
#SBATCH --gres=gpu:6000ada:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 第 0 阶段补充对照（QAEgo4D 500 题，模式 rekv_ctrl）：每题 20 组随机块（逐题置换检验 / Storey）、
# 证据 + 黑帧块、证据 + 其他视频块、所有层共用 ReKV 中间层 / 投票块。只推理。
# SMOKE=1：前 2 个视频、单进程，写 results/ctrl_smoke。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton
export DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
nvidia-smi --query-gpu=name,memory.total --format=csv
COMMON="--anno_path data/qaego4d/test_mc.json --sample_fps 0.5 --n_local 15000 --retrieve_size 64 --rand_seeds 0,1,2 --modes rekv_ctrl"
LOGD=/projects/haiqian001/vlm_agentic_rl/logs
date
if [ "${SMOKE:-0}" = "1" ]; then
  SAVE=/projects/haiqian001/vlm_agentic_rl/dependence/results/ctrl_smoke
  python -m video_qa.dep_diag_vqa $COMMON --num_chunks 1 --chunk_idx 0 --limit 2 --save_dir $SAVE
  wc -l $SAVE/*/*.partial.jsonl
else
  SAVE=/projects/haiqian001/vlm_agentic_rl/dependence/results/qaego4d
  CUDA_VISIBLE_DEVICES=0 python -m video_qa.dep_diag_vqa $COMMON --num_chunks 2 --chunk_idx 0 --save_dir $SAVE > $LOGD/dep_ctrl_${SLURM_JOB_ID}_c0.log 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 python -m video_qa.dep_diag_vqa $COMMON --num_chunks 2 --chunk_idx 1 --save_dir $SAVE > $LOGD/dep_ctrl_${SLURM_JOB_ID}_c1.log 2>&1 &
  P1=$!
  E0=0; wait $P0 || E0=$?
  E1=0; wait $P1 || E1=$?
  echo "exit codes: chunk0=$E0 chunk1=$E1"
  wc -l $SAVE/rekv_ctrl/*.partial.jsonl
fi
date
