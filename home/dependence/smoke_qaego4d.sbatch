#!/bin/bash
#SBATCH -J dep_smoke3
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 依赖诊断冒烟 v3（每模式独立进程 + 内存日志）：rekv/uniform/novideo 三模式，前 2 个视频；第二遍验证断点续跑（应全部跳过）。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton
export DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
nvidia-smi --query-gpu=name,memory.total --format=csv
SAVE=/projects/haiqian001/vlm_agentic_rl/dependence/results/smoke3
ARGS="--anno_path data/qaego4d/test_mc.json --sample_fps 0.5 --n_local 15000 --retrieve_size 64 --num_chunks 1 --chunk_idx 0 --limit 2 --rand_seeds 0,1,2 --save_dir $SAVE"
for m in rekv uniform novideo; do date; python -m video_qa.dep_diag_vqa --modes $m $ARGS; done; date
grep -h "\[mem\]" /dev/null || true
echo "=== resume check (should skip all) ==="
for m in rekv uniform novideo; do python -m video_qa.dep_diag_vqa --modes $m $ARGS 2>&1 | grep -E "videos to run"; done
wc -l $SAVE/*/1_0.partial.jsonl
