#!/bin/bash
#SBATCH -J rekv_mlvu_rest
#SBATCH -p cluster02
#SBATCH --gres=gpu:l40:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# Remaining MLVU shard-1 videos (minus the 9 h surveil_176, needs ~170 GB RAM for offloaded KV),
# run as ONE process so it gets all 96 GB of CPU RAM (2x L40 requested only for the RAM; 1 GPU used).
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton
export DECORD_EOF_RETRY_MAX=40960
export CUDA_VISIBLE_DEVICES=0
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV
mkdir -p results/llava_ov_7b/mlvu_rest/64-0.5
python video_qa/rekv_offline_vqa.py --model llava_ov_7b --sample_fps 0.5 --n_local 15000 \
  --retrieve_size 64 --save_dir results/llava_ov_7b/mlvu_rest/64-0.5 \
  --anno_path data/mlvu/dev_mc_chunk1_rest.json --debug false --num_chunks 1 --chunk_idx 0
