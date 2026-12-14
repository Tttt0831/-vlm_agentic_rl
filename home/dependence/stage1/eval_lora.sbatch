#!/bin/bash
#SBATCH -J s1_eval
#SBATCH -p cluster02
#SBATCH --gres=gpu:l40:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=2-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A 第 1 阶段评测：把训练出的 LoRA 合并进 LLaVA-OV-7B（REKV_LORA），复用第 0 阶段诊断代码，参数与第 0 阶段完全一致。
# 环境变量：LORA（lora 目录）、TAG（结果子目录名）、DATA（qaego4d|cgbench，默认 qaego4d）、MODES（空格分隔，默认 "frame_ctrl rekv uniform novideo"）。
# 结果：dependence/results_s1/<TAG>/<DATA>/<mode>/；先跑 1 个视频小测试，再两卡各跑一半；每模式独立进程；支持断点续跑。
set -euo pipefail
LORA=${LORA:?}; TAG=${TAG:?}; DATA=${DATA:-qaego4d}; MODES=${MODES:-"frame_ctrl rekv uniform novideo"}
export REKV_LORA=$LORA
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton DECORD_EOF_RETRY_MAX=40960
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV_dep
case $DATA in
  qaego4d) ANNO=data/qaego4d/test_mc.json ;;
  cgbench) ANNO=/projects/haiqian001/vlm_agentic_rl/dependence/data/cgbench_liferecord_mc.json ;;
  *) echo "unknown DATA=$DATA"; exit 1 ;;
esac
R=/projects/haiqian001/vlm_agentic_rl/dependence/results_s1/$TAG; LOGD=/projects/haiqian001/vlm_agentic_rl/logs
ARGS="--anno_path $ANNO --sample_fps 0.5 --n_local 15000 --retrieve_size 64 --rand_seeds 0,1,2"
nvidia-smi --query-gpu=name,memory.total --format=csv; date
echo "LORA=$LORA TAG=$TAG DATA=$DATA MODES=$MODES"
python -m video_qa.dep_diag_vqa $ARGS --modes frame_ctrl --num_chunks 1 --chunk_idx 0 --limit 1 --save_dir $R/smoke_$DATA
grep -q "merged LoRA" $LOGD/s1_eval_${SLURM_JOB_ID}.out || { echo "LoRA 没有被合并，停止"; exit 1; }
n=$(wc -l < $R/smoke_$DATA/frame_ctrl/1_0.partial.jsonl); echo "smoke rows=$n"
[ "$n" -ge 6 ] || { echo "SMOKE FAILED"; exit 1; }
for c in 0 1; do
  ( for m in $MODES; do CUDA_VISIBLE_DEVICES=$c python -m video_qa.dep_diag_vqa $ARGS --modes $m --num_chunks 2 --chunk_idx $c --save_dir $R/$DATA; done ) > $LOGD/s1_eval_${SLURM_JOB_ID}_c$c.log 2>&1 &
done
wait
date; wc -l $R/$DATA/*/*.partial.jsonl
