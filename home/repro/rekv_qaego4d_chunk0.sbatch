#!/bin/bash
#SBATCH -J rekv_qaego4d_c0
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=33G
#SBATCH --time=06:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# Re-run shard 0 of 2 only (shard 1 already done -> results/.../chunk1_of_2.csv).
# Shard 0 crashed on a decord EOF error; raise the retry limit as decord suggests.
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton
export DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV
python video_qa/rekv_offline_vqa.py --model llava_ov_7b --sample_fps 0.5 --n_local 15000 \
  --retrieve_size 64 --save_dir results/llava_ov_7b/qaego4d/64-0.5 \
  --anno_path data/qaego4d/test_mc.json --debug false --num_chunks 2 --chunk_idx 0
ls -la results/llava_ov_7b/qaego4d/64-0.5/
