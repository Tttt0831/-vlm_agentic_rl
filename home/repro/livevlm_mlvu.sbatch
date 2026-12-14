#!/bin/bash
#SBATCH -J livevlm_mlvu
#SBATCH -p cluster02
#SBATCH --gres=gpu:l40:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# LiveVLM on MLVU dev MC (paper 68.1), = official benchmarks/mlvu/scripts/run_eval.sh, 2 chunks on 2 GPUs.
# 2× L40 (not PRO 6000: the livevlm env torch has no sm_120 kernels; job 1746394 failed with "no kernel image").
# test_size is undefined in the official script -> run the full set (1242 entries = 1122 unique videos, 2172 questions); the
# "first 500 videos" variant is json_files[:500] of the same file, so it is a subset of this run.
# Videos = our 1 fps / short side 448 cache (load_video_fps: stride = 1/0.5 = 2, >30 min -> 1/0.2 = 5).
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/livevlm/bin:/projects/haiqian001/envs/media/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
export DECORD_EOF_RETRY_MAX=40960
P=/projects/haiqian001/vlm_agentic_rl
cd $P/code/LiveVLM
OUT=benchmarks/mlvu/outputs/0.5fps/cache_12000_clip_32_recent_2_scatter_0.5_retr_0.4
mkdir -p $OUT
for IDX in 0 1; do
  CUDA_VISIBLE_DEVICES=$IDX python3 benchmarks/mlvu/run_streaming_qa.py \
    --model_path $P/models/llava-onevision-qwen2-7b-ov \
    --gt_file benchmarks/mlvu/dev_debug_mc.json \
    --video_path $P/cache/mlvu_1fps_448 \
    --output_dir $OUT --output_name 2_$IDX --num_chunks 2 --chunk_idx $IDX \
    --test_size 100000 --max_tokens 8 --clip_frame_num 32 --fps 0.5 \
    --cache_size 12000 --recent_frames 2 --scatter_ratio 0.5 --retr_ratio 0.4 \
    > $P/logs/livevlm_mlvu_${SLURM_JOB_ID}_c$IDX.log 2>&1 &
done
wait
cat $OUT/2_0.json $OUT/2_1.json > $OUT/merge.jsonl
python3 benchmarks/mlvu/eval.py --pred_path $OUT/merge.jsonl
