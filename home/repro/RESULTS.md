# 复现结果（LLaVA-OV-7B，视频均为 1 fps / 短边 448 低清缓存，QAEgo4D 为原视频）

| 方法 | 基准 | 我们 | 论文 | 结果文件 |
|---|---|---|---|---|
| ReKV | QAEgo4D-MC test（500 题） | 56.0（CI 51.6–60.4） | 56.0 | `code/ReKV/results/llava_ov_7b/qaego4d/64-0.5/results_full.csv` |
| ReKV | MLVU dev MC（2168 题） | 68.4（1482/2167；surveil_176 一题按错算 68.36） | 68.5 | `mlvu/64-0.5/results.csv` + `2_1.partial.jsonl` + `mlvu_rest/64-0.5/1_0.csv` |
| LiveVLM | QAEgo4D-MC test | 56.6（283/500，官方 eval.py） | —（论文没报） | `code/LiveVLM/benchmarks/qaego4d/outputs/0.5fps/cache_12000_.../1_0.json` |
| LiveVLM | MLVU dev MC 全集（2172 题 / 1122 视频） | 66.9（1453/2172，CI 64.9–68.8；官方 eval.py） | 68.1 | `code/LiveVLM/benchmarks/mlvu/outputs/0.5fps/cache_12000_clip_32_recent_2_scatter_0.5_retr_0.4/merge.jsonl`（`report.txt`） |
| LiveVLM | MLVU dev MC 前 500 个视频（json_files[:500]，1015 题） | 68.0（690/1015，CI 65.0–70.8） | 68.1 | 同上，`repro/score_livevlm_mlvu.py` 筛选 |

- ReKV MLVU 分任务：anomaly 80.4 / count 34.5 / ego 66.5 / needle 75.2 / order 46.3 / plotQA 74.2 / topic 89.0；任务平均 66.6。
- LiveVLM vs ReKV（QAEgo4D 配对 498 题）：281 vs 278，只 LiveVLM 对 41、只 ReKV 对 38，精确 McNemar p=0.82 → 持平。
- LiveVLM MLVU（作业 1746699，2×L40，2 h 43 min）分任务（全集）：anomaly 69.0 / count 33.5 / ego 65.4 / needle 73.0 / order 48.3 / plotQA 74.4 / topic 88.2；任务平均 64.5。前 500 视频：anomaly 67.5 / count 34.9 / ego 66.2 / needle 72.7 / order 44.4 / plotQA 74.0 / topic 87.0。两种口径的 CI 都含论文 68.1 → 复现成功。未按格式作答 0 题。打分：`python3 repro/score_livevlm_mlvu.py <merge.jsonl>`（只读加载官方 eval.py 的 check_ans）。
- LiveVLM vs ReKV（MLVU 配对 2167 题，含 surveil_176 的 LiveVLM 行不计）：1450 vs 1482，只 LiveVLM 对 115、只 ReKV 对 147，精确 McNemar p=0.055 → 未见显著差异（ReKV 数值略高）。
- 坑：MLVU surveil_176（9 h）ReKV 需约 170GB 内存，排除；livevlm 环境 torch 不支持 PRO 6000（sm_120），只能用 A6000/L40。

## LongVT-RL · VideoMMMU（2026-11-24/26，作业 1753743 / 1753745 / 1754115，按子集各 300 题）

设置：vLLM 0.12.0 + 官方 chat template + hermes 工具解析 + lmms-eval 0.7.4（776c6162）async_openai + MCP crop_video；768 帧、fps=1、max_pixels=224²、temperature 0（模型配置 repetition_penalty 1.05）；2 卡 DP（官方 8 卡）；**不开 LLM 评委**（官方 Qwen3-235B）。

| 子集 | 规则判分（95% CI） | + 答案文字对上选项 | 理论上界* | 论文 RL dense | 论文 RL sparse |
|---|---|---|---|---|---|
| adaptation | 27.3 [22.6, 32.6] | 29.0 | 49.3 | 37.7 | 32.7 |
| comprehension | 33.3 [28.2, 38.8] | 35.7 | 49.3 | 42.3 | 44.7 |
| perception | 45.7 [40.1, 51.3] | 47.7 | 56.3 | 56.3 | 50.0 |
| 合计 900 | 35.4 [32.4, 38.6] | — | — | 45.4（均值） | — |

\* 理论上界 = 判错题中所有「答案不是单个字母」的都被评委判对。perception 需全部捞回才达论文值，不现实 → **复现未对上，三子集均低约 8 分，原因未明。**

已核对一致：768 帧（维护者 issue #10/#11 确认 RL dense 用 768）、贪心解码、逐帧作为独立图片发送（官方 single_inference 同；模型不知道帧时间与视频总长）、回看空返回（adaptation 9 / comprehension 30 / perception 35）均为模型传参错误（缺 end_time、超出时长），官方同样报错。工程偏差：qwen_vl_utils 解码降分辨率补丁（4K 视频，像素差均值 1.08/255）、2 卡 DP。
行为：调用回看 75–86% 的题，没有一题调用两次以上；回看窗口 54–82% 从 0 秒开始，中位 76–114 秒；回看失败后模型仍会描述「看到的」画面。
GitHub issues（11-26 查）：无 VideoMMMU 复现报告；VideoMME 上多人低 10–15 分（#19 RL 50.8 vs 66.1、#25 SFT 53.7 vs 64.9），维护者归因于 LLM 评委与 max_new_tokens。
运行坑与修复见 `~/vlm_agentic_rl/dependence/longvt/repro_videommmu.sbatch` 头部注释（MCP 环境变量、显存比例、/dev/shm 缓存、MALLOC_ARENA_MAX、4K 解码补丁）。

- 12-01：VideoMMMU 数据（视频 13.8GB + 标注缓存）已按 user 要求删除；复现结果与评测输出保留在 dependence/longvt/repro/。重跑需重新下载 lmms-lab/VideoMMMU 并解压。
- 12-01：MLVU 转码视频 `cache/mlvu_1fps_448`（26.6GB，原始视频早已不在）与 LongVT-SFT/RL/RFT 三个检查点（各 16.6GB）已按 user 要求删除。MLVU 结果文件与 LongVT 诊断输出保留。`code/ReKV/data/mlvu/videos` 软链接现在悬空（ReKV 原目录按约定不动）。重跑 MLVU：重新下载后用 `data_prep/transcode_mlvu.sbatch`；LongVT：`hf download longvideotool/LongVT-{SFT,RL,RFT}`。
