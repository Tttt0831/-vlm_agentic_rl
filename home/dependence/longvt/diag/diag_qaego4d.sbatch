#!/bin/bash
#SBATCH -J longvt_diag
#SBATCH -p cluster02
#SBATCH --gres=gpu:6000ada:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 第 0 阶段 · LongVT 依赖诊断（QAEgo4D 500 题，全局 64 帧，替换回看返回）。只推理。
# 环境变量：SCRIPT（默认 longvt_diag.py；时间换算版 longvt_diag_tmap.py）、EXTRA（额外参数）、CKPT_NAME（LongVT-RL / LongVT-SFT / LongVT-RFT / Qwen2.5-VL-7B-Instruct）、TAG、SMOKE=1（前 2 个视频、单进程）。
set -euo pipefail
HUB=/projects/_hdd/haiqian001/hf_cache/hub
CKPT_NAME=${CKPT_NAME:-LongVT-RL}
case $CKPT_NAME in
  Qwen2.5-VL-7B-Instruct) CKPT=$(ls -d $HUB/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/*/ | head -1);;
  *) CKPT=$(ls -d $HUB/models--longvideotool--$CKPT_NAME/snapshots/*/ | head -1);;
esac
TAG=${TAG:-$CKPT_NAME}
ENV=/projects/haiqian001/envs/longvt
export PATH=$ENV/bin:$PATH
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export VLLM_CACHE_ROOT=/projects/haiqian001/caches/vllm XDG_CACHE_HOME=/projects/haiqian001/caches/xdg
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton_longvt TORCHINDUCTOR_CACHE_DIR=/projects/haiqian001/caches/inductor
export DECORD_EOF_RETRY_MAX=409600 FORCE_QWENVL_VIDEO_READER=decord QWENVL_DECODE_MAX_LONG=896 MALLOC_ARENA_MAX=2
LOGD=/projects/haiqian001/vlm_agentic_rl/logs
S=${SCRIPT:-/home/haiqian001/vlm_agentic_rl/dependence/longvt/diag/longvt_diag.py}
EXTRA=${EXTRA:-}   # 例：--time_map index
MEMLOG=$LOGD/longvt_diag_mem_${SLURM_JOB_ID}.log
( while true; do echo "=== $(date -u +%H:%M:%S) total_rss_GB=$(ps -u $USER -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}')"; sleep 60; done ) > $MEMLOG 2>&1 &
MPID=$!; trap 'kill $MPID 2>/dev/null || true' EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "CKPT=$CKPT TAG=$TAG SCRIPT=$S EXTRA=$EXTRA"
cd /projects/haiqian001/caches
date
if [ "${SMOKE:-0}" = "1" ]; then
  CUDA_VISIBLE_DEVICES=0 python $S --ckpt $CKPT --tag ${TAG}_smoke --limit_videos 2 --batch_q 8 $EXTRA
else
  CUDA_VISIBLE_DEVICES=0 python $S --ckpt $CKPT --tag $TAG --num_chunks 2 --chunk_idx 0 $EXTRA > $LOGD/longvt_diag_${SLURM_JOB_ID}_c0.log 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 python $S --ckpt $CKPT --tag $TAG --num_chunks 2 --chunk_idx 1 $EXTRA > $LOGD/longvt_diag_${SLURM_JOB_ID}_c1.log 2>&1 &
  P1=$!
  E0=0; wait $P0 || E0=$?
  E1=0; wait $P1 || E1=$?
  echo "exit codes: chunk0=$E0 chunk1=$E1"
fi
date
