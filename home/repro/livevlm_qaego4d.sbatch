#!/bin/bash
#SBATCH -J livevlm_qaego4d
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=12:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# LiveVLM on QAEgo4D-MC test (not in the LiveVLM paper; head-to-head with ReKV on the same data).
# Hyper-parameters copied from LiveVLM benchmarks/mlvu/scripts/run_eval.sh.
# Annotation = test_mc.json + question_type field (the runner reads it); no code change.
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/livevlm/bin:/projects/haiqian001/envs/media/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64
export DECORD_EOF_RETRY_MAX=40960
P=/projects/haiqian001/vlm_agentic_rl
cd $P/code/LiveVLM
OUT=benchmarks/qaego4d/outputs/0.5fps/cache_12000_clip_32_recent_2_scatter_0.5_retr_0.4
mkdir -p $OUT
python3 benchmarks/mlvu/run_streaming_qa.py \
  --model_path $P/models/llava-onevision-qwen2-7b-ov \
  --gt_file $P/data/qaego4d/test_mc_livevlm.json \
  --video_path $P/data/qaego4d \
  --output_dir $OUT --output_name 1_0 --num_chunks 1 --chunk_idx 0 \
  --test_size 100000 --max_tokens 8 --clip_frame_num 32 --fps 0.5 \
  --cache_size 12000 --recent_frames 2 --scatter_ratio 0.5 --retr_ratio 0.4
cp $OUT/1_0.json $OUT/merge.jsonl
python3 benchmarks/mlvu/eval.py --pred_path $OUT/merge.jsonl
