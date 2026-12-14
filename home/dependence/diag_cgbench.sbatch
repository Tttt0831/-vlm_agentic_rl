#!/bin/bash
#SBATCH -J dep_cgbench
#SBATCH -p cluster02
#SBATCH --gres=gpu:6000ada:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=3-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 第 0 阶段：CG-Bench Life Record 全量 2,314 题（233 视频，1fps/448 缓存）依赖诊断（LLaVA-OV-7B）。只推理。
# 两张卡各跑一半视频（chunk 0/1），每个 chunk 依次跑 rekv → uniform → novideo（每模式独立进程，释放内存）；支持断点续跑（重提交即可）。
# 6000ada：每卡强制 64GB 内存（a6000 只有 22.5GB，最长 64 分钟视频的卸载 KV 约 21GB）。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton
export DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
nvidia-smi --query-gpu=name,memory.total --format=csv
SAVE=/projects/haiqian001/vlm_agentic_rl/dependence/results/cgbench
ARGS="--anno_path /projects/haiqian001/vlm_agentic_rl/dependence/data/cgbench_liferecord_mc.json --sample_fps 0.5 --n_local 15000 --retrieve_size 64 --num_chunks 2 --rand_seeds 0,1,2 --save_dir $SAVE"
date
(for m in rekv uniform novideo; do CUDA_VISIBLE_DEVICES=0 python -m video_qa.dep_diag_vqa $ARGS --modes $m --chunk_idx 0; done) > /projects/haiqian001/vlm_agentic_rl/logs/dep_cgbench_${SLURM_JOB_ID}_c0.log 2>&1 &
P0=$!
(for m in rekv uniform novideo; do CUDA_VISIBLE_DEVICES=1 python -m video_qa.dep_diag_vqa $ARGS --modes $m --chunk_idx 1; done) > /projects/haiqian001/vlm_agentic_rl/logs/dep_cgbench_${SLURM_JOB_ID}_c1.log 2>&1 &
P1=$!
E0=0; wait $P0 || E0=$?
E1=0; wait $P1 || E1=$?
date
echo "exit codes: chunk0=$E0 chunk1=$E1"
wc -l $SAVE/*/*.partial.jsonl
