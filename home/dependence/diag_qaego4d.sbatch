#!/bin/bash
#SBATCH -J dep_qaego4d
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=1-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 第 0 阶段：QAEgo4D-MC test 全量 500 题依赖诊断（LLaVA-OV-7B）。只推理。
# 两张卡各跑一半视频（chunk 0/1），每个 chunk 依次跑 rekv → uniform → novideo（每模式独立进程，释放内存）；支持断点续跑（重提交即可）。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton
export DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
nvidia-smi --query-gpu=name,memory.total --format=csv
SAVE=/projects/haiqian001/vlm_agentic_rl/dependence/results/qaego4d
ARGS="--anno_path data/qaego4d/test_mc.json --sample_fps 0.5 --n_local 15000 --retrieve_size 64 --num_chunks 2 --rand_seeds 0,1,2 --save_dir $SAVE"
date
(for m in rekv uniform novideo; do CUDA_VISIBLE_DEVICES=0 python -m video_qa.dep_diag_vqa $ARGS --modes $m --chunk_idx 0; done) > /projects/haiqian001/vlm_agentic_rl/logs/dep_qaego4d_${SLURM_JOB_ID}_c0.log 2>&1 &
P0=$!
(for m in rekv uniform novideo; do CUDA_VISIBLE_DEVICES=1 python -m video_qa.dep_diag_vqa $ARGS --modes $m --chunk_idx 1; done) > /projects/haiqian001/vlm_agentic_rl/logs/dep_qaego4d_${SLURM_JOB_ID}_c1.log 2>&1 &
P1=$!
E0=0; wait $P0 || E0=$?
E1=0; wait $P1 || E1=$?
date
echo "exit codes: chunk0=$E0 chunk1=$E1"
wc -l $SAVE/*/*.partial.jsonl
