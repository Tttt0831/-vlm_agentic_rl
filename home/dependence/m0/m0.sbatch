#!/bin/bash
#SBATCH -J m0
#SBATCH -p cluster02
#SBATCH --cpus-per-task=4
#SBATCH --time=1-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# M0 基线（m0_eval.py）。环境变量 CHUNK=0|1。
# 两个作业都先在文件锁内执行 prep.sh（SigLIP 特征 + 冒烟，先拿到锁的算，另一个等待后跳过），再跑各自分块。两块各跑 QAEgo4D 一半 + CG-Bench LR 一半。支持断点续跑。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache TOKENIZERS_PARALLELISM=false
M=/home/haiqian001/vlm_agentic_rl/dependence/m0; D=/projects/haiqian001/vlm_agentic_rl/dependence; R=$D/results/m0; FEAT=$R/siglip
PY=/projects/haiqian001/envs/cc_train/bin/python; RK=/projects/haiqian001/envs/rekv/bin/python
QA=$D/data/qaego4d_test_mc_v1.json; CG=$D/data/cgbench_liferecord_mc_v1.json
mkdir -p $R; nvidia-smi --query-gpu=name,memory.total --format=csv; date
mkdir -p $FEAT; flock $FEAT/.lock bash $M/prep.sh
[ -f $R/READY ] || { echo "准备未完成"; exit 1; }
date
$PY $M/m0_eval.py --dataset qaego4d --anno $QA --feat $FEAT --out $R/qaego4d_2_$CHUNK.jsonl --num_chunks 2 --chunk_idx $CHUNK
$PY $M/m0_eval.py --dataset cgbench_lr --anno $CG --feat $FEAT --out $R/cgbench_lr_2_$CHUNK.jsonl --num_chunks 2 --chunk_idx $CHUNK
date; wc -l $R/*_2_*.jsonl
