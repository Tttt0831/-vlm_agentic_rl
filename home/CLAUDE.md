# vlm_agentic_rl：VLM 智能体强化学习（"看图思考"）

2026-11-16 新建。与 `~/robot_reward/`（机器人奖励模型）是**两个独立项目**，不合并。

## 方向
让 VLM 在推理中主动调用视觉工具（裁剪放大、写代码处理图像、在视频里选时间窗等），以答案正确性为奖励做多轮 RL（GRPO 系）。具体切入点**尚未确定**，第一步是精读与定位，见 `LITERATURE_2026-11-16.md`。

## 路径
- 代码与笔记：`~/vlm_agentic_rl/`（/home 配额 50G，只放代码和文档）
- 数据、权重、日志、缓存：`/projects/haiqian001/vlm_agentic_rl/`（/projects 配额 300G，11-16 约剩 190G）
- 已有模型缓存：`/projects/haiqian001/hf_cache/hub`（含 Qwen3-VL-4B-Instruct）；HF/pip/torch 缓存一律重定向到 /projects，不要落到 /home
- 已有 conda 环境：`/projects/haiqian001/envs/`（⚠️ 11-18 查：qwen3vl venv 依赖已删除的 livecc，已损坏；可用 cc_train（torch 2.9.1+cu128、transformers 4.57.6，无 vLLM）；RL 和大批量推理需新建 verl 环境）

## 算力（2026-11-16 实查）
- 本机是集群登录节点，没有 torch，训练评测一律 sbatch
- 账号 msc：同时最多 2 个作业；每种卡最多 2 张，最好的是 RTX PRO 6000（96GB），单作业最长 3 天 → 必须写断点续训
- 抢占通道 `override-limits-but-killable`：最多 8 卡（pro6000 有 8 卡节点），会被杀并重排队，检查点要勤
- 估算：Qwen3-VL-4B GRPO + vLLM rollout 2 卡可跑；7–8B 建议 4–8 卡

## 工作约定
- 中文回复
- 作业运行期间不要改它会 re-import 的脚本
- 小样本结论要做统计检验，30 次试验判不了 ±10pp
- rm 写绝对路径
