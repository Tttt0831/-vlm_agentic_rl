#!/bin/bash
#SBATCH -J s1_siglip
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=6:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 第 1 阶段：SigLIP 特征 + 同视频难负例（预计算作业 1762541 中这一步因缺 preprocessor_config.json 失败，已补下载后重跑）。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
D=/projects/haiqian001/vlm_agentic_rl/dependence
date
python stage1/siglip_hardneg.py --anno $D/data/stage1_train_mc.json $D/data/stage1_val_mc.json --feat_dir $D/stage1_siglip
date; du -sh $D/stage1_siglip
