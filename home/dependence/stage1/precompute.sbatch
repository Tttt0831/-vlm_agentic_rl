#!/bin/bash
#SBATCH -J s1_precomp
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=8:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 第 1 阶段预计算：①基座 LLaVA-OV-7B 不给视频答训练/验证题（先验门控）；②SigLIP 特征 + 同视频难负例。只推理。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
D=/projects/haiqian001/vlm_agentic_rl/dependence
date
for sp in train val; do
  python -m video_qa.dep_diag_vqa --modes novideo --anno_path $D/data/stage1_${sp}_mc.json --sample_fps 0.5 --n_local 15000 --retrieve_size 64 --num_chunks 1 --chunk_idx 0 --save_dir $D/results/stage1_$sp
  wc -l $D/results/stage1_$sp/novideo/1_0.partial.jsonl
done
date
python stage1/siglip_hardneg.py --anno $D/data/stage1_train_mc.json $D/data/stage1_val_mc.json --feat_dir /projects/haiqian001/vlm_agentic_rl/dependence/stage1_siglip
date; du -sh /projects/haiqian001/vlm_agentic_rl/dependence/stage1_siglip
