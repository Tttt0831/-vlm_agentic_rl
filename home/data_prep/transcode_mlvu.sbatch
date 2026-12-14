#!/bin/bash
#SBATCH -J mlvu_transcode
#SBATCH -p cluster02
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/media/bin:$PATH
P=/projects/haiqian001/vlm_agentic_rl
which ffmpeg ffprobe; nproc
python3 -I /home/haiqian001/vlm_agentic_rl/data_prep/transcode_mlvu.py \
  --anno $P/data/mlvu/dev_debug_mc.json \
  --out_dir $P/cache/mlvu_1fps_448 --tmp_dir $P/tmp/mlvu \
  --fps 1 --crf 23 --workers ${WORKERS:-8} ${EXTRA:-}
