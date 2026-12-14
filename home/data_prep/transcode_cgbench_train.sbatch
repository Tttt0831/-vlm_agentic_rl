#!/bin/bash
#SBATCH -J cg_train6
#SBATCH -p cluster02
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 第 1 阶段训练数据：CG-Bench 6 个领域（3,671 题 / 370 视频，估计 ~22GB），1fps / 短边 448，与 Life Record 缓存同格式。
# workers=4：原始视频先下到 tmp 再转码删除，并发高时临时占用大，/projects 余量紧。断点续跑：已转码的跳过。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/media/bin:$PATH
P=/projects/haiqian001/vlm_agentic_rl
which ffmpeg ffprobe; nproc
python3 -I /home/haiqian001/vlm_agentic_rl/data_prep/transcode_cgbench.py \
  --anno $P/data/cgbench/cgbench.json \
  --domains "Instruction & Knowledge" "Embodied Expert" "Sports & Exercise" "Driving" "Humor/funny" "Security & Health" \
  --out_dir $P/cache/cgbench_1fps_448 --tmp_dir $P/tmp/cgbench \
  --fps 1 --crf 23 --workers ${WORKERS:-4}
ls $P/cache/cgbench_1fps_448/*.mp4 | wc -l; du -sh $P/cache/cgbench_1fps_448
