# vlm_agentic_rl（已终止，归档）

2026-11-16 至 2026-12-14 的研究项目：视频问答模型是否真正依赖视觉证据，以及「看完再问」场景下的视频记忆系统。2026-12-14 终止，本仓库为完整归档；**主要结论见 [FINDINGS.md](FINDINGS.md)**。

## 目录

| 路径 | 内容 | 原位置 |
|---|---|---|
| `home/` | 全部计划、文档、分析与作业脚本 | `~/vlm_agentic_rl/` |
| `home/dependence/` | 线 A：依赖诊断、第 1 阶段训练、Qwen 闸门、记忆系统 M0/M1；入口 `README.md`、`RESULTS.md`、`MEMORY_DESIGN_v0.md` | |
| `home/dependence/benchmark/` | 精简评测集 v1.1 的固定题目清单与生成脚本 | |
| `home/memory_compression/` | 线 B：「问题后来」记忆压缩方法综述（`SURVEY.md`） | |
| `home/repro/` | ReKV、LiveVLM（MLVU、QAEgo4D）与 LongVT（VideoMMMU）复现记录 | |
| `code/ReKV_dep/` | ReKV 副本 + 诊断（`video_qa/dep_diag_vqa.py`）与第 1 阶段 LoRA 训练（`stage1/`） | `/projects/.../code/ReKV_dep` |
| `code/UPSTREAM.md`、`code/patches/` | 上游仓库地址、提交号与改动 | |
| `projects/dependence/data/` | 评测/训练标注（含 benchmark v1.1 子集 `*_v1.json`） | `/projects/.../dependence/data` |
| `projects/dependence/results*/` | 所有逐题打分结果（`.jsonl.gz`）与报告 | |
| `projects/dependence/audit_hardneg_1201/` | 难负例人工抽查的 24 张拼图 | |
| `projects/dependence/stage1_runs/` | B2 / dep 训练日志与 LoRA 配置（权重 >100MB 未上传） | |
| `projects/logs.tar.gz` | 全部 Slurm 作业日志 | |

## 未上传、已从本地删除的数据（2026-12-14）

- QAEgo4D 原视频（11.3GB）与 0.5fps 抽帧缓存；CG-Bench 1fps/448p 转码视频（36GB，**需向 CG-Bench 申请权限后重新下载**，转码脚本 `home/data_prep/transcode_cgbench.py`）。
- SigLIP 帧/文字特征（可用 `home/dependence/m0/siglip_feats.py` 重算）、LoRA 权重（`b2_e1`、`dep_e1`，各约 150MB）。
- 线 B 下载的论文 PDF（清单 `projects/memory_compression/PAPERS_not_uploaded.txt`）。
- 本地保留未删：LLaVA-OneVision-7B 权重、conda 环境 rekv / longvt / livevlm / cc_train、Qwen3-VL-8B 等模型缓存。

## 复现要点

- 集群：Slurm，每人同时 2 个作业；评测都是只推理。
- Qwen3-VL 在 torch 2.9.1 + cuDNN 9.10 下，视觉 patch_embed 的 bf16 Conv3d 极慢（64 帧 171 秒），须换成等价 Linear（`home/dependence/qwen/qwen_gate.py` 的 `Scorer._conv3d_to_linear`）。
- 帧网格：0.5fps，网格下标 j ↔ 第 2j 秒；所有条件的取帧函数用 crc32 种子，跨模型逐题配对。
