# 文献速览（2026-11-16，来自网页搜索与摘要，未逐篇核对原文表格）

## 图像"看图思考"
- **DeepEyes**（ICLR 2026）：不需要冷启动 SFT 的端到端 RL，工具=裁剪放大，以 VeRL 插件实现。代码 https://github.com/Visual-Agent/DeepEyes （镜像 https://github.com/LPH2003/deepeyes）
- **DeepEyesV2**（arXiv 2511.05271）：冷启动 SFT + RL，加代码执行与搜索；Qwen2.5-VL-7B 底座，HRBench-8K 67.9→73.8
- **PyVision-RL**（arXiv 2602.20739）：命名并处理"交互塌缩"（RL 中模型越来越少调工具、少多轮）。
  - 归因：只看最终答案的奖励没有激励交互 + rollout 筛选不稳定
  - 修法：过采样-过滤-排序的 rollout 选择；累积工具奖励（答对时每次有效调用加小分）
  - 结果：相对 Qwen2.5-VL-7B，V* +10.2、HRBench-4K +6.5、8K +6.4；去掉工具奖励即塌缩
  - 代码 https://github.com/agents-x-project/PyVision-RL
- **OpenThinkIMG**：工具增强 VLM 框架，统一的视觉工具注册表。https://github.com/zhaochen0110/OpenThinkIMG
- IMAgent（多图）、SenseNova-MARS（搜索+裁剪）：代码状态未确认

## 视频"看视频思考"
- **LongVT**（CVPR 2026，arXiv 2511.20785）：模型自己提时间窗、调视频工具，小时级长视频；代码/数据/权重全开源
- **VITAL**（CVPR 2026，"Thinking With Videos"）：定位、剪辑工具 + RL，做长视频问答
- **VideoThinker**（CVPR 2026）：用合成工具轨迹代替 RL
- VideoRover（arXiv 2608.23329，视频 + 深度检索）、VLX-VR、SCOUT（超长第一人称视频）、Video-o3
- **可复现性警告**：*Accuracy and Cost Claims Do Not Survive Re-Execution in Agentic VideoQA*（arXiv 2607.01469）——重新跑一遍，多篇宣称的准确率和成本都站不住

## 训练框架
- verl（https://github.com/verl-project/verl）：GRPO/GSPO/DAPO 等；README 指向 Easy-R1 做多模态 RL
- OpenRLHF 0.10：多轮 VLM RL，图像可出现在 prompt 与环境反馈中
- Easy-R1：多模态 RL
- VeRL-Omni（2026-05）：偏扩散/全模态生成，不是 VLM 推理

## 已知的开放问题（候选切入点，未选定）
1. 交互塌缩只是被打了补丁，原理没讲清：什么样的任务结构才真正"需要"工具
2. 可复现性：统一重跑、统一预算的公平横评
3. RL 到底提升了感知，还是只学会了答题捷径——缺干净的诊断
4. 结合具身/机器人视频场景才有区分度（纯图像 benchmark 是红海）

## 下一步（建议）
精读 DeepEyes / PyVision-RL / LongVT / 2607.01469 四篇，确认上面哪个开放问题仍空着，再定题；同时装 RL 环境（verl 或 OpenRLHF + vLLM）并在 Qwen3-VL-4B 上复现一个最小 DeepEyes/PyVision 基线。
