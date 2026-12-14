#!/bin/bash
# M0 准备（在文件锁内执行，两个作业谁先拿到锁谁算）：SigLIP 画面特征 → 1 个视频冒烟 → READY。已完成的步骤自动跳过。
# 文字特征（需要 sentencepiece）已在登录节点用 rekv 环境 CPU 预先算好（siglip_feats.py --part text）；这里只检查它在不在。
set -euo pipefail
M=/home/haiqian001/vlm_agentic_rl/dependence/m0; D=/projects/haiqian001/vlm_agentic_rl/dependence; R=$D/results/m0; FEAT=$R/siglip
PY=/projects/haiqian001/envs/cc_train/bin/python
QA=$D/data/qaego4d_test_mc_v1.json; CG=$D/data/cgbench_liferecord_mc_v1.json
[ -f $R/READY ] && { echo "READY 已存在，跳过准备"; exit 0; }
for ds in qaego4d cgbench_lr; do [ -s $FEAT/$ds/text.jsonl ] || { echo "缺文字特征 $ds"; exit 1; }; done
if [ ! -f $FEAT/qaego4d/done ]; then $PY $M/siglip_feats.py --dataset qaego4d --anno $QA --out $FEAT --part images; touch $FEAT/qaego4d/done; fi
if [ ! -f $FEAT/cgbench_lr/done ]; then $PY $M/siglip_feats.py --dataset cgbench_lr --anno $CG --out $FEAT --part images; touch $FEAT/cgbench_lr/done; fi
date
rm -f $R/smoke.jsonl
$PY $M/m0_eval.py --dataset qaego4d --anno $QA --feat $FEAT --out $R/smoke.jsonl --limit_videos 1
python3 -c "
import json; rs=[json.loads(l) for l in open('$R/smoke.jsonl')]
for r in rs[:10]: print(r['condition'], r['n_frames'], r['recall'], round(r['logp_correct'],3), r['acc_argmax'], r.get('gate_time'), (r.get('gate_scores') or [])[:4])"
if [ $(wc -l < $R/smoke.jsonl) -lt 9 ]; then echo SMOKE FAILED; exit 1; fi
touch $R/READY
