#!/bin/bash
#SBATCH -J rekv_mlvu
#SBATCH -p cluster02
#SBATCH --gres=gpu:l40:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# ReKV (internal retrieval) on MLVU dev multiple-choice, LLaVA-OV-7B. README command; paper: 68.5.
# Videos = low-res cache (1 fps, short side 448); ReKV samples 0.5 fps from it.
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton
export DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m video_qa.run_eval --num_chunks 2 --model llava_ov_7b --dataset mlvu \
  --sample_fps 0.5 --n_local 15000 --retrieve_size 64
