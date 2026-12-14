#!/bin/bash
#SBATCH -J cg_lifereco
#SBATCH -p cluster02
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/media/bin:$PATH
P=/projects/haiqian001/vlm_agentic_rl
which ffmpeg ffprobe; nproc
python3 -I /home/haiqian001/vlm_agentic_rl/data_prep/transcode_cgbench.py \
  --anno $P/data/cgbench/cgbench.json --domains "Life Record" \
  --out_dir $P/cache/cgbench_1fps_448 --tmp_dir $P/tmp/cgbench \
  --fps 1 --crf 23 --workers ${WORKERS:-8} ${EXTRA:-}
