#!/bin/bash
#SBATCH -J gate_p10
#SBATCH -p cluster02
#SBATCH --gres=gpu:6000ada:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=1-12:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 第 1 阶段闸门 P1.0：LLaVA-OV-7B 帧级「证据混在干扰里」对照（模式 frame_ctrl），QAEgo4D 500 题 + CG-Bench Life Record 2,314 题。只推理。
# 先跑 2 个视频的小测试并检查行数，通过后再跑全量；支持断点续跑。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
R=/projects/haiqian001/vlm_agentic_rl/dependence/results; LOGD=/projects/haiqian001/vlm_agentic_rl/logs
COMMON="--sample_fps 0.5 --n_local 15000 --retrieve_size 64 --rand_seeds 0,1,2 --modes frame_ctrl"
QA="--anno_path data/qaego4d/test_mc.json"; CG="--anno_path /projects/haiqian001/vlm_agentic_rl/dependence/data/cgbench_liferecord_mc.json"
date
python -m video_qa.dep_diag_vqa $COMMON $QA --num_chunks 1 --chunk_idx 0 --limit 2 --save_dir $R/p10_smoke
n=$(wc -l < $R/p10_smoke/frame_ctrl/1_0.partial.jsonl); echo "smoke rows=$n (期望 8 题 × 6 = 48)"
[ "$n" -ge 40 ] || { echo "SMOKE FAILED"; exit 1; }
for c in 0 1; do
  ( CUDA_VISIBLE_DEVICES=$c python -m video_qa.dep_diag_vqa $COMMON $QA --num_chunks 2 --chunk_idx $c --save_dir $R/qaego4d
    CUDA_VISIBLE_DEVICES=$c python -m video_qa.dep_diag_vqa $COMMON $CG --num_chunks 2 --chunk_idx $c --save_dir $R/cgbench ) > $LOGD/gate_p10_${SLURM_JOB_ID}_c$c.log 2>&1 &
done
wait
date; wc -l $R/qaego4d/frame_ctrl/*.partial.jsonl $R/cgbench/frame_ctrl/*.partial.jsonl
