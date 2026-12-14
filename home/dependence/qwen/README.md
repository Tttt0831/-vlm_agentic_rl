# Qwen3-VL-8B 帧级小闸门（2026-12-01）

作业 1764451（2×PRO 6000，`gate.sbatch` → `qwen_gate.py`），结果 `/projects/haiqian001/vlm_agentic_rl/dependence/results/qwen8b_gate/`。

## 设计
- 原生 HF Qwen3-VL-8B-Instruct（cc_train 环境），不经 ReKV。只推理。
- 帧与 LLaVA-OV 已有结果**逐题相同**（取帧函数原样搬来，crc32 种子）：测试集 novideo / fev_only / fpad_s0 / random_s0；训练抽样 500 题 null / only / pos / same / hard8（同筛选作业 1764017）。
- 每帧缩放到面积≈448²（约 192–209 token/帧，LLaVA 196）；每帧重复一次，时间戳=真实秒数。
- QAEgo4D 先按 0.5fps 网格抽帧成小视频（`extract_qaego4d_grid.sh`，`check_grid.py` 核对与 decord 同帧）。
- 数据：benchmark v1.1（QAEgo4D 482 题含计数附加项、CG-Bench LR 1,216 题）。

## 判定标准（结果出来前登记）
- **G1 基座更强**：QAEgo4D 与 CG LR 上「只给证据」准确率比 LLaVA 同题高 ≥10 分（精确 McNemar p<0.05）。
- **G2 仍被干扰拉低**：「只给证据 − 证据+同视频随机补齐」> 0 且 McNemar p<0.05（至少 CG LR 显著，QAEgo4D 方向一致）。G2 不成立 = 换强基座后这个问题消失，依赖训练的动机随之消失，如实报告。
- **G3 难负例与裁判**：训练抽样上，Qwen「只给证据对 ∧ 只给 8 个难负例错」的比例 vs LLaVA 同题；人工标注 24 题里的 A/B/C 类与 Qwen 判断是否一致（只看方向）。用于决定 Qwen 能否当筛题裁判。
- 附带报告：「用上」= s(证据+随机补齐) − s(同数量随机)，按题型、计数/非计数分行；n<100 的组不下结论。

## 12-02 修复记录
- 首轮作业 1765441/1765442 极慢（约 4 分钟一题）：cc_train（torch 2.9.1+cu128、cuDNN 9.10）里视觉 patch_embed 的 bf16 Conv3d 64 帧单次 171 秒。已换成等价 Linear（stride=kernel，`Scorer._conv3d_to_linear`），≈0 秒，输出差在 bf16 舍入量级。计时脚本 `profile_one.py`、`profile_vision.py`。
- 重投为 1766175（PRO 6000，chunk 0）/ 1766176（A6000，chunk 1）；作业里先用新版重跑冒烟并与旧版对比 logp。已完成的 66 题（Conv3d 版）续跑时保留。
