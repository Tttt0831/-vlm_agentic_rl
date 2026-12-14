#!/bin/bash
#SBATCH -J qwen_gate
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=1-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# 线A：Qwen3-VL-8B 帧级小闸门（qwen_gate.py）。环境变量 CHUNKS=要跑的分块（默认 "0 1"，每块占一张卡；可拆成两个单卡作业分别跑 0 和 1）。① 抽 QAEgo4D 0.5fps 网格帧并核对；② 1 个视频冒烟；③ 两卡各跑一半：QAEgo4D 482 题、CG-Bench LR 1,216 题、CG 训练抽 500 题。支持断点续跑。
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache TOKENIZERS_PARALLELISM=false
Q=/home/haiqian001/vlm_agentic_rl/dependence/qwen; D=/projects/haiqian001/vlm_agentic_rl/dependence; R=$D/results/qwen8b_gate; LOGD=/projects/haiqian001/vlm_agentic_rl/logs
PY=/projects/haiqian001/envs/cc_train/bin/python
GRID=/projects/haiqian001/vlm_agentic_rl/cache/qaego4d_grid448
mkdir -p $R
nvidia-smi --query-gpu=name,memory.total --format=csv; date
mkdir -p $GRID; flock $GRID/.lock bash $Q/extract_qaego4d_grid.sh $Q/qaego4d_v1_videos.txt $GRID  # 加锁：两个作业不会同时抽同一批视频
echo "网格视频 $(ls $GRID/*.mp4 | wc -l) / 147"; date
V0=$(head -1 $Q/qaego4d_v1_videos.txt)
[ -f $GRID/.checked ] || { /projects/haiqian001/envs/rekv/bin/python $Q/check_grid.py $V0 $GRID/$(basename $V0) && touch $GRID/.checked; }  # 12-02 已在登录节点核对两个视频通过
if [ ! -s $R/smoke.jsonl ]; then
$PY $Q/qwen_gate.py --dataset qaego4d --anno $D/data/qaego4d_test_mc_v1.json --out $R/smoke.jsonl --limit_videos 1
fi
n=$(wc -l < $R/smoke.jsonl); echo "smoke rows=$n"; [ "$n" -ge 4 ] || { echo "SMOKE FAILED"; exit 1; }
python3 -c "
import json; rs=[json.loads(l) for l in open('$R/smoke.jsonl')]
for r in rs[:8]: print(r['condition'], r['n_frames'], r['n_vis_tokens'], r['correct'], round(r['logp_correct'],3), r['acc_argmax'])"
if [ ! -s $R/smoke_linear.jsonl ]; then
$PY $Q/qwen_gate.py --dataset qaego4d --anno $D/data/qaego4d_test_mc_v1.json --out $R/smoke_linear.jsonl --limit_videos 1
fi
python3 -c "
import json
a={(r['question'],r['condition']):r for r in map(json.loads,open('$R/smoke.jsonl'))}; b=[json.loads(l) for l in open('$R/smoke_linear.jsonl')]
d=[abs(r['logp_correct']-a[(r['question'],r['condition'])]['logp_correct']) for r in b]; s=sum(r['acc_argmax']==a[(r['question'],r['condition'])]['acc_argmax'] for r in b)
print(f'Conv3d vs Linear：logp_correct 最大差 {max(d):.4f}，平均差 {sum(d)/len(d):.4f}；argmax 一致 {s}/{len(b)}')"
g=0
for c in ${CHUNKS:-0 1}; do
  ( CUDA_VISIBLE_DEVICES=$g $PY $Q/qwen_gate.py --dataset qaego4d --anno $D/data/qaego4d_test_mc_v1.json --out $R/qaego4d_2_$c.jsonl --num_chunks 2 --chunk_idx $c
    CUDA_VISIBLE_DEVICES=$g $PY $Q/qwen_gate.py --dataset cg_train --anno $D/data/stage1_train_mc_hard_v1.json --out $R/cg_train_2_$c.jsonl --num_chunks 2 --chunk_idx $c --train_sample 500
    CUDA_VISIBLE_DEVICES=$g $PY $Q/qwen_gate.py --dataset cgbench_lr --anno $D/data/cgbench_liferecord_mc_v1.json --out $R/cgbench_lr_2_$c.jsonl --num_chunks 2 --chunk_idx $c
  ) > $LOGD/qwen_gate_${SLURM_JOB_ID}_c$c.log 2>&1 &
  g=$((g+1))
done
wait
date; wc -l $R/*_2_*.jsonl
