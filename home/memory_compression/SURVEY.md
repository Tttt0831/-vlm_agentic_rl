# 线 B 综述：记忆压缩谱系 —— 「问题后来」时，现有方法把什么留下来、又怎么读回去

> 2026-11-19。入口见 `README.md`；主计划 `../PLAN_2026-11-18.md`。本文只做文献整理，不含我们的实验。
> 论文全文在 `/projects/haiqian001/vlm_agentic_rl/memory_compression/papers/`（17 篇新读 + 10 篇已在 Notion「论文精读」库）。

---

## §0 范围与读法

**「后提问」场景**（本文唯一关注的设定）：模型先（流式地）看视频 V，看的时候**不知道问题**，只能在预算 B 内保留信息；问题 q 在看完或中途某时刻才到达，此时只能用保留下来的记忆作答，部分方法允许再检索或回看原视频。核心约束是「写记忆时 query 不可见」（query-agnostic write）。

**「先提问」只作对照**：写记忆时就知道问题的方法（AKS 式按问题选帧、VideoTree 按问题建树、Sprout 问题来了才看），本文仅在相关处点名，不展开。

**六个问题**（=README §1，贯穿全篇）：
1. 存成什么（§2 逐方法 + §1 总表）
2. 谁决定留什么（§3.1）
3. 问题来了怎么读、能否找回（§3.2）
4. 预算/压缩率、标准基准是否真考记忆（§3.3）
5. 每种表示可能丢哪类证据（§4，严格分「论文证据」与「假设」）
6. 还空着什么（§5）

**T1–T4 证据分档**（来自 PLAN §1，用来谈「可能丢什么」）：
- **T1** 可命名属性（颜色、出现了什么物体）
- **T2** 计数与顺序
- **T3** 精细空间位置
- **T4** 身份追踪与状态变化（换位、遮挡后去向）

**标注约定**：✅ = 已读原文并核对表号/节号；🔎 = 仅摘要。`[论文证据]` = 原文测到的；`[假设]` = 我们留给 P1 检验的，**不是**原文结论。数字凡来自抓取工具的二级摘要（非逐字原表）一律标 `[摘要]`，谨慎引用。

---

## §1 全谱系一览表

按**表示**分组（= 回答 Q1）。"写时知否问题"一列是本线最关键的筛选条件。

| 方法（年份/会议） | 表示 | 写入决策 | 写时知否问题 | 读出 | 能否找回 | 训练 | 开源 |
|---|---|---|---|---|---|---|---|
| **原始帧 / 帧预算** |
| 均匀采样（基线） | 原始帧 | 固定步长 | 否 | 直接用 | 否 | 免 | — |
| SimpleStream ✅ (2604.02317) | 最近 N 帧原始 | 滑窗，丢窗外 | 否 | 直接用近期帧 | 否* | 免 | ✅ |
| TimeChat-Online ✅ (2504.17343, ACM MM'25) | 视觉 token | 差分丢弃（相邻帧相似即删） | 否 | 直接用 | 否 | 需(微调) | ✅ |
| AdaCodec ✅ (2606.02569, 已入库) | 视觉 token | **预测误差**（预测得了的帧只发 16 token） | 否 | 直接用 | 需 | — | — |
| VAP ✅ (2605.01662, 已入库) | 原始帧 | 生成模型"想象"后挑差异最大 32 帧 | **是**(用题) | 直接用 | 否 | 免 | — |
| **视觉 token / KV 缓存** |
| MovieChat ✅ (2307.16449, CVPR'24) | 视觉 token | 相似度合并（相邻帧加权平均） | 否 | 直接用 | 否 | 免(记忆模块) | ✅ |
| MA-LMM ✅ (2404.05726, CVPR'24) | 帧特征库 | 相似度合并取平均 | 否 | 直接用 | 否 | 需(Q-Former) | ✅ |
| Flash-VStream ✅ (2406.08085, 本版未见会议†) | 视觉 token(STAR) | 聚类+可学习注意力摘要 | 否 | 直接用+簇内检索 | 部分(300帧buffer) | 需 | ✅ |
| StreamMem ✅ (2508.15717, 已入库) | KV | 注意力淘汰（对话模板当代理问题） | 否 | 直接用 | 否 | 免 | — |
| InfiniPot-V ✅ (2506.15745, NeurIPS'25) | KV | 规则：时间冗余(TaR)+Value范数(VaN) | 否 | 直接用 | 否 | 免 | ✅ |
| DeltaS ✅ (2609.27470) | 全注意力层KV | 规则：循环状态漂移 ΔS 打分 | 否 | 直接用 | 否 | 免 | 空仓库 |
| StreamingVLM ✅ (2510.09608, ICLR'26) | KV(sink+滑窗) | 规则：留 sink+最近视觉/文本窗 | 否 | 直接用 | 否 | 需(SFT) | ✅ |
| LiveVLM ✅ (2505.15269, 已入库) | KV | 视觉 token 间注意力压缩+分散保留 | 否 | 分页检索(去位置编码) | 部分 | 免 | ✅(MIT) |
| ReKV ✅ (2503.00540, 已入库) | 全量KV(卸CPU) | 全存不压 | 否 | **检索**(问题query匹配帧key) | 能 | 免 | ✅ |
| ReMem ✅ (2610.05940) | 压缩token(SCM)+片段key(RVM) | 通用提示注意力压缩 | 否 | 检索回放 | 部分(RVM缓冲内) | 免 | — |
| StreamFlow ✅ (2608.10949) | 稀疏GOP token+GOP latent | 残差打分+相似合并 | 否 | VAS<0.10 触发检索注入 | 部分 | 需(压缩器LoRA) | — |
| ShallowStream ✅ (2609.02780) | 浅层KV作索引 | 因果构建+可选簇压缩 | 否 | 文本gate→检索→全深度重prefill | LC-off能/LC-on否 | 免 | ✅ |
| **隐向量 / 记忆 token** |
| SelectStream ✅ (2606.16353, NeurIPS'26) | 隐向量(latent evidence graph) | surprise切段+可学习门控写/合并 | 否(但读出query化) | 图检索注入 latent token | 部分(合并非删) | 需(多模块) | ✅ |
| LatentStream ✅ (2609.04131, 已入库) | 6 个隐向量 token | 问题来后测试时优化（熵奖励） | **是**(读出时) | 直接用 | 否 | 免 | — |
| **权重** |
| MaLoW ✅ (2610.22070, 已入库) | rank-8 LoRA 权重 | 循环超网络，只靠答题损失 | 否 | 直接用（改权重） | 否 | 需 | — |
| **文字 / 结构化实体事件** |
| VideoTree ✅ (2405.19209, CVPR'25) | caption 树 | 规则聚类+LLM按**问题**打分建树 | **是** | 直接用 | 否 | 免 | ✅ |
| VideoAgent ✅ (2403.11481, ECCV'24) | 字幕+对象记忆库(带重识别) | 离线规则（分段/跟踪/重识别） | 否 | 检索+**回看**(VQA工具) | 部分 | 免 | ✅ |
| Sprout ✅ (2609.35497, 已入库) | 文字记忆树 | 问题来了才看、边看边写 | **是** | 直接用+高帧率回看 | 回看能 | 免 | 仅README |
| WTI ✅ (2609.37035, 已入库) | 带时间标签文字笔记 | RL（回看奖励模仿教师） | 否 | 直接用+回看原视频 | 回看能 | 需(RL) | — |
| VideoEvolve ✅ (2610.10183, 已入库) | 记忆（交替RL） | RL（同时训"记什么"和"怎么取"） | 否 | 直接用+回看 | 回看能 | 需(RL) | — |
| **专做"延迟提问"** |
| ProtoKV ✅ (2606.26762, ICML'26) | 近端精确KV+远端原型库(summary-state) | 规则：挤出的token归入原型、细化非覆盖 | 否 | 直接用(原型解码为伪KV) | 否(逐token) | 免 | 一作仓库有码‡ |
| **触发"何时回忆"** |
| FlashBack ✅ (2610.01192) | 内部视觉表示+KV历史单元 | 在线因果写入（无上限） | 否 | **问题分类路由**→检索Side-KV | 能 | 免(冻结) | 承诺 |
| WeaveTime ✅ (2602.22142, CVPR'26) | KV 对（全部追加不压缩） | 全存 | 否 | **预测熵门控**(H<0.6)→C2F检索 | 能 | 需(SOPE LoRA) | ✅ |
| Dreamcatcher ✅ (2611.31765) | 按事件段保留的视觉 token | **世界模型(V-JEPA 2)预测误差**+覆盖，随时间衰减 | 否 | 检索 12 段→**证据门**(Yes/No 分差)→最多 4 段 | 部分(已保留的段) | 免 | 仅项目页 |

\* SimpleStream 本体不能找回；其 Visual-RAG 对照用离线 CLIP 索引可检索历史。
† Flash-VStream：ICCV 2025 录用的是后续版本 2506.23825（底座换成 Qwen，未读），本文读的 2406.08085 在 arXiv 上无会议备注。
‡ ProtoKV：官方仓库 kaist-ina/ProtoKV 只有 README（"Code release in progress"）；第一作者 Le Tu Ngoc Minh 的个人仓库 lwx270901/ProtoKV 已有推理与评测代码。
会议与开源状态于 2026-11-19 核查，详见 §6.4。

---

## §2 逐方法卡片（按表示分类 = 回答 Q1「存成什么」）

每张卡片九项：**①表示 ②写入策略 ③读出 ④能否找回 ⑤预算/压缩率 ⑥训练 ⑦基准数字(表号) ⑧开源 ⑨可能丢的证据**（⑨中原文测到的标`[论文证据]`，我们的推断标`[假设]`）。

### §2.1 原始帧 · 帧预算

**均匀采样（基线）** —— 固定步长取 k 帧。一切压缩方法的对照。缺点在 §3.3：标准长视频基准上均匀采样已经很强，很多"记忆"方法相对它只涨 1–2 分。

**SimpleStream ✅（A Simple Baseline for Streaming，2604.02317，NTU S-Lab，预印本）**
- ①最近 N 帧**原始未压缩**帧+问题，无专门记忆。②规则滑窗，丢弃窗外帧，与问题无关。③直接用近期帧。④本体不能找回；其 Visual-RAG 对照用离线 CLIP 索引检索 top-5 历史块。⑤预算=窗口帧数 N∈{2,4,8,16}，1 FPS，无压缩。⑥免训练，Qwen2.5-VL-7B / Qwen3-VL-8B。⑦OVO-Bench 4 帧均 67.70、StreamingBench 80.59（Table 1，均超 HERMES）；**Visual-RAG 每题都检索历史，总分反掉 2.3**（Table 4，Overall 66.0→63.7）：需要历史的 EPM +7.1、ASI +6.1 上涨，看当前画面的 OCR −8.1、ACR −7.3、OJR −9.2 与拒答类 HLD −12.4 下降。⑧开源 github.com/EvolvingLMMs-Lab/SimpleStream。⑨OVO 分轨报告 STU(空间)、ASI(顺序)等`[论文证据]`，但未按 T2/T3/T4 系统拆分。
- **意义**：强对照——"只留最近几帧原始像素"在现有流式基准上就逼近甚至超过复杂记忆法；每题都加历史检索时，涨的是少数需要历史的题，跌的是多数看当前画面的题，总分为负。它自己把 **"recent-first, history-on-demand"（只在证据不足时访问历史）列为未来方向，尚未实现**（§6）——这正是本线关心的空位之一。

**TimeChat-Online ✅（2504.17343，"80% Visual Tokens are Naturally Redundant"，ACM MM 2025）**
- ①视觉 token（ViT 后、进 LLM 前丢弃）。②**差分丢弃 DTD**：逐 patch 比较相邻帧（像素 L1 或特征余弦），相似即删，保留原 M-RoPE 位置；规则式、无注意力、**query-agnostic**（Fig.1 明示"without any user-query guidance"）。③直接用保留 token；场景切换触发主动回答。④不能找回。⑤计量=丢弃率（非固定预算）：τ_feat=0.25 丢~85%、=0.5 丢~45%。⑥**需训练**：微调时每 batch 50% 概率应用丢弃，Qwen2.5-VL-7B 全参微调 projector+LLM。⑦StreamingBench 实时理解 100%→75.36、↓82.6%→73.64（**−1.72**，Table 1）；OVO-Bench ↓84.8%→45.6（Table 2）；MLVU Action Counting 34.0→42.2、Action Order 40.9→49.4（Table 8 `[摘要]`）。⑧开源 github.com/yaolinli/TimeChat-Online（训练/评测代码、7B 权重、139K 数据，限研究用途）。⑨StreamingBench 子项有 SU(空间)、CT(计数)`[论文证据]`：**CT 在 ↓82.6% 时从 57.98 降到 53.72**，是少数掉分的子项。

**AdaCodec ✅（2606.02569，已入库）** —— ①视觉 token。②**用预测误差决定记什么**：仿视频编码，预测得了的帧（P 帧）只发运动矢量+残差压成 16 token，预测不了的（I 帧）发完整 256 token。③直接用。⑥需训练。⑦Qwen3-VL-8B 上用 1/7 token 不掉分，等预算时全面提升，时序/运动类收益更明显。⑨`[论文证据]`时序运动类受益；`[假设]`残差压缩可能糊掉 T3 细位置。

**VAP ✅（2605.01662，已入库，先提问对照）** —— 用视频生成模型（CogVideoX）根据少量帧+**题目**"想象"整段，挑和想象差别最大的 32 帧。属 query-aware，且相对均匀 32 帧提升很小、计算很重。仅作"生成模型选帧"的对照。

### §2.2 视觉 token / KV 缓存

#### (a) 相似度合并

**MovieChat ✅（2307.16449，CVPR 2024）**
- ①视觉 token，短期 FIFO + 长期合并库。②**ToMe 风格相似度合并**：对相邻帧 token 逐位置余弦相似度取均值，反复合并最相似的一对相邻帧（加权平均），parameter-free、query-agnostic。③直接用（global 用长期库；breakpoint 拼当前帧）。④被合并帧不能找回（已平均）。⑤2048 帧→256 长期条目（约 8×，推算）。⑥记忆模块免训练，EVA-CLIP+BLIP-2 Q-Former。⑦MovieChat-1K global 62.3、breakpoint 48.3（Table 3）。⑧开源 github.com/rese1f/MovieChat（已迁至 wenhaochai/MovieChat，BSD-3）。⑨只分 multi-choice/open-ended，无 T2/T3/T4 分项。`[假设]`相邻帧平均会把**重复事件合掉(T2)**、把长得像的物体混在一起(T4)。

**MA-LMM ✅（2404.05726，CVPR 2024）**
- ①两记忆库（视觉帧特征库 + 可学习 query 库），存特征非 KV/文字。②与 MovieChat 同族的**相似度合并取平均**：超阈值 M 时在每个空间位置算相邻时刻余弦相似度，对最相似一对做平均（长度减 1、时间顺序保留），query-agnostic。③直接用（Q-Former cross-attn 读视觉库）。④不能精确找回。⑤预算=记忆库长度 M（原文未给具体数）。⑥**只训 Q-Former**（视觉编码器+Vicuna-7B 冻结）。⑦LVU 均 63.0（+3.8 vs S5，Table 1）、Breakfast 93.0、COIN 93.2（Table 2）；**对比 FIFO 直接丢弃：MBC 合并在同 32 token 下优 1.7–4.5 分**（Table 8）；免训练插入也有效（Table 7，ActivityNet 29.9→37.2）。⑧开源 github.com/boheumd/MA-LMM（MIT）。⑨LVU 的 7 类是 relation/scene/genre 等，**不含计数/空间/身份**；`[假设]`同 MovieChat。

#### (b) 隐式摘要（聚类 + 可学习注意力）

**Flash-VStream ✅（2406.08085；本版本未见会议，ICCV 2025 录用的是后续版本 2506.23825，底座换成 Qwen，未读）**
- ①视觉 token，STAR 四块：空间(最近1帧)/时序(25簇质心)/抽象(25个可学习注意力摘要token)/检索(3块)+300帧特征缓冲。②聚类(时序 K-means)+可学习 Semantic Attention(抽象)，**作者明确反对"问题相关编码"**（理由：延迟不可接受），query-agnostic。③问题来后直接读整块记忆；检索记忆按"最大簇"选，**与问题无关**。④部分找回（仅最近 300 帧 buffer）。⑤固定 681 token。⑥需训练（Semantic Attention+projector+阶段二 LLM），CLIP+Vicuna-7B。⑦自建 VStream-QA：RVS-Ego 57.3、RVS-Movie 53.1（Table 1）；消融去时序记忆掉最多（−3.9/−4.7，Table 4）。⑧开源 github.com/IVGSZ/Flash-VStream（Apache-2.0，含 7B 权重）。⑨VStream-QA 有 Ordered Event / Sequence Validation（≈T2 顺序）但未按题型报数。

#### (c) 注意力淘汰（硬内存上限，query-agnostic）

**StreamMem ✅（2508.15717，已入库）** —— ①KV。②用**对话模板 token 当"代理问题"**在不知道真实问题时按注意力压缩到固定大小。③直接用。⑥免训练。⑦**关键证据**：MLVU 上知道真实问题只多 1.2 分、6K 缓存≈全量 50K（自家消融）→ 标准基准对"不知道问题"不敏感。⑨`[假设]`注意力淘汰在计数/顺序上风险高（证据分散）。

**InfiniPot-V ✅（2506.15745，NeurIPS 2025）**
- ①每层 KV 的 Key/Value。②**两条规则**：TaR（对过去帧 Key 做 patch 级余弦相似度，选最不冗余）+ VaN（Value 的 ℓ2 范数当语义重要性，按层自适应池化）；超内存阈值 |M| 原地压到 |C|，**query-agnostic**（原文把依赖末尾 token=用户问题的注意力打分明确标为 query-dependent 加以区分）。③直接用。④不能找回。⑤|M|/|C|=0.75 默认，**50K 输入压到 6K**；Jetson Orin 上 500 秒显存 39.0→~10.7 GB（**降 94%**，Table 6 `[摘要]`）。⑥免训练，4 个开源 MLLM。⑦6K 时 Qwen2-VL-7B VideoMME 63.9→62.8、LongVideoBench 58.8→58.4（Table 1 `[摘要]`）；4K 时 OVO 平均 53.6 > Uniform 51.7（Table 4 `[摘要]`）。⑧开源 github.com/aiha-lab/InfiniPot-V（论文本身许可 CC-BY-NC-SA）。⑨MLVU 分 Topic/Needle/AO/AC 等但未展开，无 T2/T3/T4 系统报告。

**DeltaS ✅（2609.27470）**
- ①混合骨干(Qwen3.5-9B，24 层 Gated DeltaNet+8 层全注意力)中**全注意力层的 KV**；线性注意力的循环状态(固定 48 MiB)只当打分信号。②**规则：状态漂移 ΔS**——每层算 ‖S_after−S_before‖/‖S_before‖，对层平均，每个 1 秒 chunk 一个分数；超预算保留 4 sink+1024 recent，其余按 ΔS 时间分桶取 top-k。query-agnostic、免训练。③直接用。④不能找回。⑤M=8192≈256 MiB≈1 分钟视频；保留率约 1.8%(LVBench)–36.4%(EgoSchema)。⑥免训练（冻结 Qwen3.5-9B）。⑦6 基准平均：Full 63.2、DeltaS 58.7(M8192，**−4.5**)/60.5(M16384，−2.7)，**比最强 query-agnostic 基线 StreamMem +2.1/+1.7**（LVBench +5.6，Table 1）；信号开销仅 forward 的 1.9%。⑧论文写有 github.com/MaumAI-Company/DeltaS，但 2026-11-19 查该仓库为空。⑨计数：StreamingBench Counting 60.1（附录 B `[摘要]`）；无顺序/空间/身份专门数字。

#### (d) 注意力汇聚 + 滑窗

**StreamingVLM ✅（2510.09608，ICLR 2026，MIT-HanLab）**
- ①KV cache：attention sink 文本 token + 最近文本窗 + 最近视觉窗，旧视觉 token 先淘汰。②规则（留 sink+滑窗），query-agnostic（任务是流式解说，无查询输入）。③直接用（无检索，§3.2.1 明确对比 ReKV）。④不能找回。⑤sink 512 + 文本窗 512 + 视觉窗 16 s。⑥**需训练**：从 Qwen2.5-VL-7B SFT，重叠短块全注意力训练，约 128 H100-days。⑦Inf-Streams-Eval 对 GPT-4o-mini 胜率 66.18（Table 1）；LongVideoBench 54.70→59.00（**+4.30**）、OVO Realtime 56.00→61.96（Table 3）；消融去 contiguous RoPE 胜率塌到 25.09（Table 4）。⑧开源 github.com/mit-han-lab/streaming-vlm。⑨MVBench 含 counting/temporal order 技能但只报总分。

#### (e) 全存 + 检索

**ReKV ✅（2503.00540，已入库）** —— ①全量 KV 卸 CPU，不压。②全存。③**检索：问题 query 匹配帧 key** 取回相关帧。④能找回。⑥免训练。⑦**关键证据**：QAEgo4D 召回率 70% 却只追回 oracle 增益的约 1/4（均匀 53.0 / 内部检索 56.0 / oracle 64.4）；我们复现 MLVU 68.4，分任务**计数 34.5、顺序 46.3 最低**。⑨`[论文证据]`检索对计数/顺序帮助有限；`[假设]`字面 query 匹配不到 T2–T4 证据（=PLAN H3）。

**LiveVLM ✅（2505.15269，已入库）** —— ①KV。②按视觉 token 间注意力压缩（+最近帧+分散保留），query-agnostic。③问题来后**去掉位置编码再分页检索**。④部分。⑥免训练。⑦24GB 显存内和 ReKV、StreamMem 差距仅约 1 分。⑧开源(MIT)。

**ReMem ✅（2610.05940）**
- ①压缩视觉 token（SCM，固定长度缓冲）+ 每片段一个 key 向量（RVM）。②**GQC 用通用提示("Describe the image")算文本-视觉注意力取 top-r**（默认 r=0.7），query-agnostic；论文明确论证"按单一问题压缩会不可逆丢信息"故选 query-agnostic。③问题来后对问题 token 池化，与各 key 余弦相似度检索最相似片段拼接回放；**对每个问题都检索、无门控**。④SCM 不可逆、RVM 仅缓冲内可找回。⑤预算=SCM 长度+RVM 缓冲；r=0.7。⑥免训练，Qwen2.5-VL-7B/LLaVA-OV-7B/Qwen3-VL-8B。⑦StreamingBench 上下文子集：Qwen2.5-VL-7B 平均 31.2→**42.4**（ACU 24.8→44.8、MCU 25.2→36.8，Table 1）；OVO 回溯子集 41.3→44.9（HLD 22.6→29.6，Table 1）；检索 1 段最佳、增到 3 段反掉（Table 5 `[摘要]`）。⑧未找到代码。⑨用 SQA/MCU/ACU/EPM/ASI/HLD 子任务，未按 T2/T3/T4；计数/状态变化仅案例图非定量。

**StreamFlow ✅（2608.10949）**
- ①中期记忆=稀疏 GOP 的 patch token（I 帧全留，P 帧留 ρ=50%）；长期记忆=GOP 级视觉 latent（容量 96 GOP）。②**残差打分**（像素残差决定留哪些 patch）+ 长期满容量时合并相邻最相似 I 帧，query-agnostic。③近期直接用；**视觉注意力分 VAS<0.10 时触发**检索 top-4 GOP 压成 32 latent 注入。④部分（被残差滤掉的 patch 未编码不可回；合并的 GOP 由合并表示替代）。⑤中期 32 帧、长期 96 GOP；解码上下文 −37.8%、峰值显存 13.68→10.80 GiB、延迟 −50.4%（Table 3 `[摘要]`）。⑥**需训练**（压缩器=Qwen3.5-9B+LoRA，答题主干冻结），标签由 Qwen3.5-27B 生成。⑦StreamingBench 67.73（比 LiveVLM-7B +4.63，Table 1）、RTVU 81.55、**CT 计数 67.02**（Table 2，比 TimeChat-Online +9.04）；去长期记忆 VideoMME-Long 62.11→51.67（Fig.5 `[摘要]`）。⑧未开源。⑨CT 有数字`[论文证据]`，顺序/空间/身份未命名划分。**延迟**：评测只在问题结束时间戳后揭示，但没测延迟-性能关系。

**ShallowStream ✅（2609.02780）**
- ①**浅层 KV 作历史索引**：每单元只过浅层 0..P−1（Qwen3-VL-8B 取 P=5），存各层 K/V+输入级视觉编码 H⁰+时间戳；可选长历史簇压缩。②因果构建+相似度簇压缩，query-agnostic。③**先用纯文本 query-logit gate 判断是否需要历史**；需要时 query 在浅层与历史 KV 做 token voting 取 top 单元，再 max-min 多样性选 K 个，最后把选中单元全深度重新 prefill（≈重算，非回看原帧）。④LC-off 全详细单元可检索找回；LC-on 簇压缩后成员个体不可找回。⑤Mem(M_T)≤B，B 具体值原文未给；1024 帧峰值显存 LC-on~18 GiB、LC-off 21.76 GiB。⑥免训练（gate 阈值用 200 条合成 query-only 样本校准一次）。⑦OVO-Bench Qwen3-VL-8B 54.7→**69.5**（LC-off，Real-time 66.1→80.9、Backward 43.3→58.1，Table 1，优于 OASIS 67.7/SimpleStream 66.4）；单帧 prefill 快 52.1×。⑧开源 github.com/CURRENTF/ShallowStream。⑨OVO 分 Real-Time/Backward 子轨有数但缩写未展开，无法对应 T2/T3/T4。

### §2.3 隐向量 / 记忆 token

**SelectStream ✅（What Should a Streaming Video Model Remember?，2606.16353，NeurIPS 2026 poster）**
- ①**隐向量**：冻结 VLM 的投影视觉嵌入，经 segment encoder 编码存为 latent evidence graph 的节点（固定容量，避免 raw-frame replay）。②**SAW** 按 surprise=注意力变化+特征变化决定切段；**LVM 可学习门控**决定更新已有节点还是新建；满容量按相似度+优先级惩罚**合并**。写入公式不接收问题（query-agnostic 写），但训练时用带时间戳的证据标注监督写入与检索。③**读出 query-conditioned**：问题编码后算节点分→top-k 种子→图路由→注入 M=8 个 latent evidence token 进冻结 VLM。④部分找回（合并非删除，合并节点仍可被检索）。⑤节点容量 N=256、子图 B=64、注入 M=8。⑥**需训练**（冻结 VLM，训 segment encoder/门控/query encoder/GAR/校准层），Qwen2.5-VL-7B & Qwen3-VL-8B。⑦StreamingBench 81.42、OVO 65.71、MLVU 73.0（Table 3）；**Recall@M 0.72、T-Overlap 0.53 vs 随机记忆 0.07/0.04**（Table 5 `[摘要]`，说明学到的写入确实承载了证据）。⑧开源 github.com/Haonan-Ge/selectstream（2026-09 发布代码、配置与训练数据准备）。⑨StreamingBench 子项 CT 70.99、SU 73.80 等（Table 8 `[摘要]`），未按 T2/T3/T4 命名。
- **意义**：本谱系里对"写入该留什么"做得最系统的一篇——写入侧可学习门控+合并、读出侧图检索、并用证据标注监督，Recall@M 直接验证了"学到的记忆承载证据"。但它需要训练整套模块，且写入仍 query-agnostic、读出 query-conditioned。

**LatentStream ✅（2609.04131，已入库）** —— ①6 个隐向量 token。②**问题来后测试时优化**（熵奖励，置信度低→高）吸收检索到的证据。③直接用。⑥免训练。⑦OVO-Bench +10.2，**但不加任何检索、只优化置信度就涨 4.3** → 提升未必来自记忆内容。⑨`[假设]`隐向量 token 极少（6 个），难承载精细 T3/T4。

### §2.4 权重

**MaLoW ✅（2610.22070，已入库）** —— ①把历史压进 **rank-8 LoRA 权重**。②循环超网络，**只靠下游答题损失**，冻结底模只看最近 2 秒。③直接用（改权重）。⑥需训练。⑦Qwen3-VL-4B 上 OVO-Bench 57.3→69.3；**缺"同数据微调、不加记忆"的对照** → 增益可能部分来自微调本身。⑨`[假设]`权重记忆是全局有损压缩，难定位单个 T3 位置/T4 身份。

### §2.5 文字 / 结构化实体事件

**VideoTree ✅（2405.19209，CVPR 2025，先提问对照；开源 github.com/Ziyang412/VideoTree，MIT）** —— ①caption 树。②规则聚类 + **LLM 按问题对簇打相关性分**建树 → **query-aware**（Algorithm 1 输入含问题）。③直接用。⑥免训练 GPT-4。⑦EgoSchema 子集 66.2、NExT-QA 75.6、Video-MME long 54.2（Table 1–2）。**结论：先提问方法，仅作对照**，不计入"问题后来"谱系。

**VideoAgent ✅（2403.11481，ECCV 2024，Fan 等）**
- ①**结构化双记忆**：时序记忆(每 2 秒一段的 LaViLa 字幕+ViCLIP 特征+字幕 embedding) + **对象记忆库**(CLIP 特征表 + SQL 库，对象 ID/类别/出现段，含 ByteTrack+CLIP/DINOv2 **重识别**)。②离线规则构建，**写入不接收问题**（Algorithm 1 无 query）→ query-agnostic 写；读出阶段工具调用才由问题驱动。③**检索 + 回看**：GPT-4 作代理循环调 caption_retrieval / segment_localization / **visual_question_answering（作用于指定时刻的原视频段）** / object_memory_querying（LLM 生成 SQL）。④部分能（VQA 工具可回看字幕未覆盖的原视频段）。⑤段数计（2 秒/段），无压缩率。⑥免训练，GPT-4+多模块。⑦EgoSchema 全集 60.2/子集 62.8（Table 1）、WorldQA MC 39.28（Table 4）、NExT-QA 子集 70.8（Table 5）；**对象记忆消融 +15.3、去重识别掉到 48.7**（Table 6 `[摘要]`）。⑧开源 github.com/YueFan1014/VideoAgent（Apache-2.0）。⑨`[论文证据]`计数(SQL 查对象库)、顺序(时序记忆段号)、身份追踪(重识别)都有机制与例子；空间位置未明确。
- **意义**：唯一把 **T4 身份追踪**显式做成"对象记忆库+重识别"的结构化方案，且读出能回看原视频——与本线"问题后来+可回看"设定高度契合（虽靠 GPT-4 代理、非端到端）。

**Sprout ✅（2609.35497，已入库，先提问对照）** —— 问题来了才低帧率分段看、边看边写文字记忆树、需细节时高帧率回看；不训练。**写成文字后丢掉画面准确率不降**（与"像素冗余"一致）。属 query-aware（写记忆时已知问题），作对照。

**WTI ✅（2609.37035，已入库）** —— ①带时间标签文字笔记。②**RL**，但回看奖励是模仿教师。③直接用+回看原视频，流式+问题异步到达。⑥需训练。⑦**只有记忆 48.2，加回看 73.4**，但没按证据类型拆分、消融有混淆。**与我们设定最接近**（PLAN 已列为主要界限）。

**VideoEvolve ✅（2610.10183，已入库）** —— ①交替智能体 RL。②**同时训"记什么"和"怎么取"**，用"只用记忆 vs 允许回看"的配对结果判断瓶颈在哪侧。⑥需训练。⑦写记忆用 27B 大模型（对比不对等），把配对判断只当训练信号、未按能力类型报告差距。**与我们最接近**。

### §2.6 专做"延迟提问"

**ProtoKV ✅（2606.26762，ICML 2026，KAIST）**
- ①**两层**：近端=精确 KV 环形缓冲(最近 W token)；远端=固定容量 K_max 的**原型库(summary-state)**，每原型存中心+质量+PQ 残差统计+空间统计，**不存远端 token 的 KV 实例**。②规则，query-agnostic 维护：被挤出近端的最旧 token 按 continuity-aware 代价归入原型，后续更新表现为**细化而非覆盖**，质量越大注意力权重越高。③**直接用**：每原型解码为 S=8 个伪 KV token 与近端精确 KV 拼接送入标准 attention。④不能逐 token 找回（残差统计只近似恢复"模式"）。⑤预算 |M|=W+K_max·S；RVS 用 24k、OVO/StreamingBench 用 4k。⑥免训练（PQ 码本 k-means 初始化非梯度）。⑦Table 1：RVS-Ego(24k) LLaVA-OV 58.6 > InfiniPot-V 57.8 > SWA 55.7；OVO(4k) 54.8 > 54.2 > 53.5；**长延迟下比 token 保留最多高 12.5 分**。⑧官方仓库 github.com/kaist-ina/ProtoKV 只有 README（"Code release in progress"）；第一作者个人仓库 github.com/lwx270901/ProtoKV 已有推理与评测代码。⑨MLVU 任务型(Table 10 `[摘要]`)：顺序 54.8、**计数 36.9(最弱项)**、大海捞针 79.7；空间/身份未单独给数。
- **延迟实验（本线最关心）**：把查询时间后移 t_q=t0+Δ（Δ 以分钟计）、只保留答案不随时间变的回溯题，**Figure 3** 展示"增益随延迟 Δ 增大而增大"；Δ=0→30 时完整版 LLaVA-OV RVS-Ego 59.0→54.3（−4.7），Qwen2.5-VL 61.0→48.2（−12.8，Table 6 `[摘要]`）→ **证据被挤出有界内存后，掉分随延迟显著扩大**，这是"问题后来"痛点的直接测量。

### §2.7 触发"何时回忆"

**FlashBack ✅（2610.01192，预印本，截至 2026-11-19 未见录用记录）**
- ①内部视觉表示 + KV 历史单元 h_i=(R_i,Δ_i)，**不转文字**；历史单元无容量上限。②在线因果写入（完整观察后即加入），**query-agnostic 写**。③**问题分类路由决定是否回忆**：冻结 VLM 零样本把问题分到时间证据类别——Historical/Interaction/Aggregation→Recall，Predictive→Native；Current 再分 Boundary/Ongoing→Native、Persistent/Outcome→Recall；路由在检索之前完成。Recall 时构造独立 Side-KV（检索历史+近期+问题过冻结解码器），**答完即弃、不写回**。④能找回（可命中 >20 分钟前）。⑤无内存预算/压缩率；默认检索 K=1。⑥**免训练**（冻结 StreamingVLM-7B / Mage-VL-4B，路由与检索都用冻结模型）。⑦Table 1（MA=StreamingBench 多模态对齐子集；CRR=OVO-Bench 线索累积后作答子集）：从不回忆 69.60/41.67 → 每题都回忆 70.40/60.83 → 直接二元路由 69.20/41.67（CRR 增益丢失）→ **结构化路由 72.80/60.83**；oracle 路由 78.80/65.42（附录 Table 8）。Table 2：只用近期 16 秒（K=0）73.60/55.42，加 1 个历史页 72.80/60.83——历史帮 CRR、在 MA 上略伤；K>1 无增益。Table 3 是**注入方式**对照：用随机噪声/全零冒充历史页 MA 跌到 33.20/26.80（说明取回的页有内容），真实历史页直接拼进缓存 64.40/45.83，Side-KV 隔离注入 70.40/60.83（说明怎么注入也有影响）。主结果 Table 5（StreamingVLM/Mage-VL）：CRR +19.16/+10.00、REC +0.72/+10.32、ASI 0/+6.08，**HLD −4.84/−0.54**（作者：取回的历史与问题相关却不构成其前提的证据，模型更难拒答无依据问题）。⑧承诺开源("will be announced later")。⑨计数 REC/CT、动作顺序 ASI 有提升`[论文证据]`；空间/身份未测。
- **意义**：把"**何时**回忆"做成显式的问题分类路由，而非每题都检索。相对每题都回忆，路由在 MA 上 +2.4、CRR 持平；离 oracle 路由还差 6.0/4.6 分。

**WeaveTime ✅（2602.22142，CVPR 2026）**
- ①KV 对，**全部追加、不压缩不丢弃**。②全存，query-agnostic 写。③**预测熵门控**：先用短窗口 C 答当前问题得 a⁰，算预测熵 H_t，**H_t<δ(=0.6) 直接输出，否则进入 Coarse-to-Fine 回忆**（帧级余弦粗筛→token 级 late-interaction maxSim 细选 top-K，上限 64 帧）。触发信号是**模型自身答案的不确定性**，在问题到达后计算→读时的、问题条件化的。④能找回（不丢弃）。⑤无固定记忆预算（持续增长），回忆预算 top-K≤64 帧。⑥**需训练**：SOPE 时序重建目标（"这些片段被打乱，列出各自真实时间范围"再答题），LoRA on LLaVA-OV-7B，30K 离线样本；推理基于 ReKV。⑦Table 2：OVO Real-Time 平均 WeaveTime 68.82 vs ReKV 61.72（**+7.10**）、StreamingBench 72.13 vs StreamBridge 68.39；消融加 SOPE +5.82（Table 1）。⑧开源 github.com/zhangyl4/weavetime（评测脚本齐全，LoRA 权重在 ModelScope）。⑨顺序(SOPE 专攻)、计数、空间在基线诊断表有数`[论文证据]`，身份/状态未报告。
- **意义**：与 FlashBack 互补——同样解"何时读历史"，但用**不确定性**而非问题分类当触发信号，且选择全存+读时回忆。

**Dreamcatcher ✅（2611.31765，CMU/西北大学/UIUC，预印本，2026-11-24）**
- ①按事件段保留的视觉 token（视觉记忆库放主机内存）。②**写入信号=世界模型的意外程度**：冻结的 V-JEPA 2 ViT-L 用滑动窗口历史预测下一块的特征，按 patch 算归一化预测误差 u（式 1）；按误差峰值、累积量和时长切事件段（§3.3）；每段保留比例随时间衰减 r(a)=ρ+(1−ρ)e^{−a/T}（ρ=0.3，T=20 s，式 2），预算中一部分按余弦相似度最远点采样保证覆盖，其余按 u 从高到低分配；query-agnostic（§3.1「记忆更新不能依赖未来问题」）。③**问题到达后**：最近一段全保留；用问题与段的平均嵌入相似度检索 12 个候选段，再让答题模型逐段判断是否有用（首位 Yes 与 No 的 logit 差 ≥2.2），最多放入 4 段；都不过则只看最近一段（§3.4）。④部分（只能找回保留下来的 token）。⑤默认保留约 45% 的历史 token；离线基准用基线 34–43% 的输入 token（§4.3）。⑥**免训练**，阅读器 LLaVA-OV-7B / Qwen2.5-VL-7B / Qwen3-VL-8B / Qwen3.8-27B。⑦OVO-Bench Overall：Qwen3.8-27B 78.9、Qwen3-VL-8B 76.4（Table 1）；读取全部 1fps 历史 73.2（图 6）；Video-MME 长视频组 71.0（基线 67.8，Table 3）。**写入信号对比**（Table 4，Qwen3-VL-8B，ρ=0.30）：只求覆盖 68.4 / 覆盖+随机 68.3 / 覆盖+帧差 72.0 / **覆盖+世界模型意外 76.4**；证据门比不打分的检索前 4 段高 1.9（图 7）。⑧代码未公开，仅项目页 jinxihe03.github.io/dreamcatcher。⑨OVO、StreamingBench、StreamBench 按子任务报告，未按 T1–T4 拆分。
- **意义**：「此处有事件」这一半目前最强的免训练信号，且直接证明语义层面的意外比像素帧差强约 4 分（同一读者、同一预算）。没有学「这里会被问」，也没有「用真实问题指导压缩」的上限对比。读出侧的证据门与线 A「混入无关内容会掉分」是同一类问题的应对。我们 12-01 的 CPU 检查（`event_prior/RESULTS.md`）只测了像素级变化，语义意外能否预测证据位置仍待测。
- 作者自述局限（附录 D.1）：需额外加载 V-JEPA 2 与 PE-Core（约 3.7 GiB）；阅读器必须能读写原生视觉 token 并读取 Yes/No 首位 logit，只返回文本的 API 无法使用。

---

## §3 横切分析（回答 Q2–Q4）

### §3.1 谁决定留什么（Q2）

把"写入时谁决定留什么"归为六类（均在 query-agnostic 前提下，除标注外）：

| 写入信号 | 代表方法 | 机制 | 证据/隐患 |
|---|---|---|---|
| **规则·相似度/新颖度** | MovieChat、MA-LMM、TimeChat-Online、InfiniPot-V(TaR)、StreamFlow | 相邻帧/token 相似即合并或丢弃 | `[论文证据]`MA-LMM 合并优于 FIFO 1.7–4.5 分(Table 8)；`[假设]`会合掉重复事件(T2)、混淆相似物体(T4) |
| **规则·滑窗/最近优先** | SimpleStream、StreamingVLM、WeaveTime(写) | 只留最近窗口（+sink） | `[论文证据]`SimpleStream 近期窗口已逼近 SOTA；证据一旦离开窗口即不可回(除非另配检索) |
| **注意力打分** | StreamMem(代理问题)、InfiniPot-V(VaN)、LiveVLM、ReMem(GQC 通用提示)、DeltaS(状态漂移) | 按注意力/范数/状态变化给 token 打分留 top | `[论文证据]`DeltaS 比 StreamMem +2.1(Table 1)；用"代理问题/通用提示"回避"不知道真实问题" |
| **预测误差** | AdaCodec、Dreamcatcher（世界模型）、（StreamFlow 残差） | 预测得了的帧只存残差；或世界模型预测不准的地方多留 | `[论文证据]`AdaCodec 1/7 token 不掉分、时序类更佳；Dreamcatcher 世界模型意外 76.4 > 帧差 72.0 > 只求覆盖 68.4（Table 4） |
| **下游答题损失 / 可学习门控** | MaLoW(LoRA)、SelectStream(门控)、Flash-VStream(Semantic Attn) | 端到端学"记什么" | `[论文证据]`SelectStream Recall@M 0.72≫随机 0.07(Table 5)；MaLoW `缺不加记忆对照` |
| **RL** | WTI、VideoEvolve | 以答题（±回看模仿）为奖励 | `[论文证据]`WTI 记忆 48.2→回看 73.4；均未按证据类型拆 |

**一句话**：绝大多数"问题后来"方法靠**相似度/注意力/预测误差**三类无监督信号；只有少数（SelectStream、MaLoW、WTI、VideoEvolve）用下游损失或 RL 端到端学写入，且其中几篇缺干净对照或未按能力类型拆分。

### §3.2 问题来了怎么读、能否找回（Q3）

| 读出方式 | 代表 | 能否找回被压掉的 | 关键证据 |
|---|---|---|---|
| **直接用**（记忆即上下文） | MovieChat、MA-LMM、TimeChat-Online、InfiniPot-V、DeltaS、StreamingVLM、ProtoKV、LatentStream、MaLoW | 多数**不能**（合并/淘汰不可逆）；ProtoKV 只近似"模式" | 直接用=赌写入时留对了 |
| **检索压缩记忆** | ReKV、LiveVLM、ReMem、StreamFlow、SelectStream、ShallowStream | 取决于是否全存：ReKV 全存能、ReMem/StreamFlow 部分 | **ReKV：召回 70% 只追回 ~1/4 oracle 增益** → 取回≠答对 |
| **回看原视频** | VideoAgent、Sprout、WTI、VideoEvolve | 能（回到像素） | WTI 记忆 48.2→回看 73.4；但哪类证据才需回看，无人按 T 拆 |
| **带门控的读**（何时才读历史） | FlashBack(问题分类)、WeaveTime(不确定性)、ShallowStream(文本 gate)、StreamFlow(VAS)、Dreamcatcher(证据门) | 同上 | FlashBack 路由比每题都回忆 MA +2.4（CRR 持平）；SimpleStream 每题都检索总分 −2.3；Dreamcatcher 证据门比直接放入检索前 4 段 +1.9 |

**两条反复出现的硬证据**：
1. **取回 ≠ 答对**：ReKV 在 QAEgo4D 召回 70%，却只追回 oracle 增益约 1/4（均匀 53.0/检索 56.0/oracle 64.4）；MLVU 顺序题检索甚至有害。
2. **每题都读历史：需要历史的题涨，不需要的题跌**：SimpleStream 的 Visual-RAG 对每题都加历史，EPM +7.1、ASI +6.1，但 OCR −8.1、ACR −7.3、OJR −9.2、HLD −12.4，总分 −2.3（Table 4）；FlashBack 回忆时 HLD 也下降（Table 5）。所以"这题要不要读历史"值得单独决定，FlashBack/WeaveTime 做的就是这件事。`[我们的归纳，非原文结论]` 没有论文把"何时读"与"读什么"作为两个因素对比过，不能说哪个更重要；FlashBack 路由相对每题都回忆的增益只有 MA +2.4。

### §3.3 预算、压缩率、标准基准是否真考记忆（Q4）

**压缩率-掉分点**（同口径下的代表）：
- TimeChat-Online：丢 ~82.6% 视觉 token，StreamingBench 实时理解仅 −1.72（Table 1）。
- InfiniPot-V：50K→6K（约 8×），VideoMME −1.1、峰值显存降 94%（Table 1/6 `[摘要]`）。
- DeltaS：保留约 1.8–36%，6 基准平均 −4.5(M8192)/−2.7(M16384)，比 StreamMem 高 2 分（Table 1）。
- MA-LMM：合并到 32 token 仍优于同预算 FIFO 1.7–4.5 分（Table 8）。
- ProtoKV：**压缩率不是重点，延迟才是**——Δ=0→30 分钟掉 4.7~12.8 分（Table 2/6 `[摘要]`）。

**"标准基准不考记忆"的硬证据**（本线最重要的方法论警示）：
- **StreamMem**：MLVU 上知道真实问题只多 1.2 分、**6K 缓存≈全量 50K** → 在这些基准上"不知道问题"几乎不损失，说明基准没在考"问题后来"的记忆。
- **SimpleStream**：只留最近 2–4 帧原始帧就逼近/超过复杂记忆法，每题都加历史检索总分还掉 2.3 → 现有流式基准的"记忆"需求被近期窗口大量满足。
- **AdaCodec**：1/7 token 不掉分 → 大量视觉 token 冗余。
- **TimeChat-Online**：标题即"80% 视觉 token 天然冗余"。

→ `[假设，留给 P1]` 现有长视频/流式基准的多数题目，证据要么在近期窗口、要么靠语言先验可答；**真正"看完才问、且证据被压掉、必须精确记住 T3/T4"的题目稀少**。ProtoKV 的延迟协议、ReKV 的 QAEgo4D 证据片段、我们 PLAN §7 的 TOC/SVCBench/VideoZeroBench 是少数能把这件事逼出来的测试台。**哪些基准真考记忆，是 P1 要先回答的。**

---

## §4 每种表示可能丢哪类证据（回答 Q5）

**严格区分两栏**：`[论文证据]`=原文在该表示上直接测到的；`[假设]`=我们据机制推断、留给 P1（§2/§3 诊断矩阵）检验，**非原文结论**。

| 表示 | `[论文证据]`（原文测到的掉分/弱项） | `[假设]`（机制上最可能丢的证据类型） |
|---|---|---|
| **原始帧少存/差分丢弃**（均匀、SimpleStream、TimeChat-Online） | TimeChat-Online 计数 CT 在丢 82.6% 时从 57.98→53.72（Table 1）| T2 计数/顺序（帧被跳过，事件漏数）；T4 换位（关键瞬间可能恰被当"冗余"丢掉） |
| **相似度合并**（MovieChat、MA-LMM） | 未按 T2/T3/T4 报告（只有活动/关系分类） | **T2**（相邻相似帧被平均→重复事件合掉）、**T4**（长得像的物体/状态被合在一起） |
| **注意力/范数淘汰**（StreamMem、InfiniPot-V、DeltaS、ReMem） | ReKV 检索 MLVU 计数 34.5/顺序 46.3 最低（我方复现）| **T2/T3**：分散且低注意力的证据（精确位置、某次计数）被淘汰；代理问题/通用提示的注意力未必对齐真实问题 |
| **池化/聚类摘要**（Flash-VStream、StreamFlow latent） | StreamFlow 去长期记忆 VideoMME-Long 62.11→51.67 | **T3** 空间分辨率（池化损失）、**T2** 顺序（簇质心打乱时序） |
| **极少隐向量 token**（LatentStream 6 个、SelectStream 注入 8 个） | LatentStream 不检索只优化置信度就涨 4.3（增益存疑）| T3/T4：几个 token 容量上限，难承载精细位置与多物体身份 |
| **权重**（MaLoW LoRA rank-8） | 缺"同数据微调不加记忆"对照 | T3/T4：全局有损压缩，难定位单个位置/身份 |
| **文字摘要**（VideoTree*、Sprout*、WTI、VideoEvolve 的文字部分） | Sprout：写成文字丢画面准确率不降（但是先提问）| **T3** 精确像素位置（语言难无损记"在图像哪个坐标"）；需实体 ID 才能做 **T4** |
| **结构化实体/事件**（VideoAgent 对象记忆库） | VideoAgent 去重识别掉 7.3 分（Table 6 `[摘要]`）| 若重识别错→T4 身份混淆；需显式对象库才接得住 T4 |
| **全存+检索**（ReKV、WeaveTime、ShallowStream LC-off） | ReKV 召回 70% 只追回 1/4 增益 | 风险不在"存不下"而在**取不齐(T2)**、**跨时间对不上同一物体(T4)**；字面 query 匹配不到 T2–T4 证据(PLAN H3) |
| **summary-state 原型**（ProtoKV） | 延迟 30 分钟掉 4.7–12.8 分（Table 2/6 `[摘要]`）| 残差统计近似"模式"→T3 精确位置、T4 具体身份可能被平均成原型 |

**跨表示的两条假设（给 P1）**：
- `[假设 A]` 从 T1→T4，"压缩记忆 vs 回看像素"的差距单调变大（=PLAN H2）：T1 可命名属性语言可无损记录，T3/T4 需精确像素或显式实体结构。现有论文**无一按 T1–T4 拆分报告**此差距——这是 P1 的核心空位。
- `[假设 B]` 相似度合并类(MovieChat/MA-LMM)和注意力淘汰类(StreamMem/InfiniPot-V)在 T4 换位/身份题上应明显弱于结构化对象记忆(VideoAgent)；但没有论文在同一测试台上做过这个对照。

---

## §5 还空着什么（回答 Q6）

1. **没有人按证据类型(T1–T4)报告"压缩记忆 vs 回看像素"的差距。** 所有方法（WTI 记忆 48.2→回看 73.4、VideoEvolve 的配对判断）都只报总分或把它当训练信号，不拆分哪类证据必须回看。→ **P1 的诊断矩阵正填这个空**（PLAN §P1，A5/A6/A7 × T1–T4）。

2. **"何时回忆"刚被打开，但触发信号与证据类型的关系没人拆。** FlashBack（问题分类）、WeaveTime（不确定性）、ShallowStream（文本 gate）、StreamFlow（VAS）各用一种信号决定是否读历史；SimpleStream 与 FlashBack 都显示每题都读历史会让看当前画面类和拒答类（HLD）题目下降；但**没人回答"哪类证据(T3/T4)才真的需要触发回看"**。→ 对应 PLAN H4（RL 的回看是否集中到 T3/T4）。

3. **"延迟提问"只有 ProtoKV 一篇正面做，且只在计数型回溯题上。** ProtoKV 证明掉分随延迟 Δ 扩大（Figure 3），但其测试题主要是计数（MLVU 计数还是最弱项 36.9）。→ **长视频 + 有证据时间窗 + T4 身份/状态 + 可变延迟**的干净测试台几乎空白（PLAN §8 结论：T4 是缺口）。

4. **"取回≠答对"的鸿沟无人机制性解释。** ReKV 召回 70% 只追回 1/4 增益、MLVU 顺序题检索有害，但为什么取回了还答不对（是定位、还是读出、还是消费路径），没有论文拆解。→ 与 user 过往 robot_memory 的结论（信息在系统内但消费/读出路径是瓶颈）呼应，值得在 P1 用输入臂对照逼问。

5. **标准基准的"记忆需求"没被审计过。** StreamMem/SimpleStream/AdaCodec 各自零散地显示"基准不太考记忆"，但没有系统工作量化"某基准多少题真需要压缩记忆才能答"。→ P1 的 A0（不给画面测泄漏）、A1 vs A7（均匀 vs oracle 窗口）正是这个审计。

6. **端到端学写入的方法太少且对照不干净。** 只有 SelectStream（可学习门控，Recall@M 0.72 是正面证据）、MaLoW（缺不加记忆对照）、WTI/VideoEvolve（RL，混淆未清）在学"记什么"。写入该学成什么，仍是开问题。

---

## §6 附录：核实记录与 Notion 同步

### 6.1 本次新读（17 篇，🔎→✅）

全部通过 arXiv HTML 逐字核实（前约 40k 字符为逐字原文，其余为抓取工具二级摘要，已在正文对二级来源标 `[摘要]`）。PDF 全文在 `/projects/haiqian001/vlm_agentic_rl/memory_compression/papers/`：

TimeChat-Online(2504.17343)、InfiniPot-V(2506.15745)、DeltaS(2609.27470)、SelectStream/What-Remember(2606.16353)、StreamingVLM(2510.09608)、ShallowStream(2609.02780)、StreamFlow(2608.10949)、ProtoKV(2606.26762)、MovieChat(2307.16449)、MA-LMM(2404.05726)、Flash-VStream(2406.08085)、WeaveTime(2602.22142)、VideoTree(2405.19209)、VideoAgent(2403.11481)、FlashBack(2610.01192)、ReMem(2610.05940)、SimpleStream(2604.02317)。12-01 补读 Dreamcatcher(2611.31765)，正文逐字读至 §5 与附录 D.1，附录 A–C 中段为二级摘要。

### 6.2 补检索发现、本文未展开的相关工作

- **S-EMBER ✅**（2607.02689，Meta FAIR/Reality Labs）：Ray-Ban Meta 眼镜第一人称视频 3,141 段/约 388 小时/9,448 题，人工在自然触发点 T 出题（证据须在 T 之前，o3 盲答过滤语言捷径），模型只看 V[0,T]，须同时给答案和证据时间段（GQ@0.5 联合指标）。8 类：视觉细节/动作序列/时长/计数/时间顺序/物体比较/物体最后位置/空间推理，**无身份追踪、状态变化**。人类 91.4%、GQ 0.698；Gemini 3.1 Pro 42.9%/0.297；Qwen3-VL-32B 24.3%/0.163；盲 GPT-4o 2.7%（Table 3）。**按证据距离分组**（Fig.4b）：人类各段 88–93%，Gemini 0–30s 50.3%→>8min 29.2%，Qwen3-VL-32B 28.7%→11.5%。代码 github.com/facebookresearch/S-EMBER（基于 lmms-eval，含 Qwen3-VL/InternVL3.5 评测脚本）；数据 HF facebook/S-EMBER，门控（自动批准），**CC-BY-NC-4.0**，3,141 个 mp4 随数据提供（HF API 2026-11-19 查）。会议：预印本。**注意**：评测是在 [0,T] 上均匀采 128 帧、问题与帧一起给，无记忆预算，不是"后提问"协议；可作 T2/T3 + 证据距离测试台，但要自己套流式+预算协议。
- 另见 GROVE(2608.02392，分层记忆)、WeaveTime 同簇的 Semantic-Aware Adaptive Visual Memory(2605.07897)、StreamMeCo(2604.09000)，均为 KV/记忆压缩变体，机制与上表已覆盖的同族，未单列。

### 6.3 加入 Notion「论文精读」库的 8 篇（本次新增）

已在库的 10 篇（ReKV/StreamMem/LiveVLM/MaLoW/VideoEvolve/LatentStream/AdaCodec/VAP/Sprout/WTI）不重复。新增 8 篇覆盖本线的不同机制轴：
1. **TimeChat-Online** —— 差分丢弃，"80% token 冗余"的代表。
2. **InfiniPot-V** —— 硬内存上限的规则式 query-agnostic KV 压缩（NeurIPS'25）。
3. **MA-LMM** —— 相似度合并记忆库的奠基（CVPR'24）。
4. **SelectStream** —— 隐向量证据图 + 可学习写入门控，写入侧做得最系统。
5. **ProtoKV** —— 唯一正面做"延迟提问"的 summary-state 记忆（ICML'26）。
6. **FlashBack** —— "何时回忆"做成问题分类路由。
7. **WeaveTime** —— "何时回忆"用不确定性门控（全存+读时回忆）。
8. **SimpleStream** —— 强反论基线："只留最近帧"已逼近 SOTA；每题都检索历史时总分 −2.3（记忆类题涨、当前画面类和 HLD 跌）。

（**不加 MemEvo，按 user 要求。**）

### 6.4 录用与开源核查（2026-11-19）

查法：arXiv API 的作者备注（comment）字段；GitHub API 查仓库元数据和实际文件；HF API 查数据集许可；以上都查不到的再搜网页。「预印本」= arXiv 无录用备注、仓库 README 无录用信息、网页检索也没找到。已在精读库的 10 篇（ReKV、StreamMem 等）本次未复查。

| 论文 | 会议/状态 | 依据 | 代码 | 权重/数据 |
|---|---|---|---|---|
| TimeChat-Online | **ACM MM 2025** | 仓库 README | ✅ yaolinli/TimeChat-Online（BSD-3，限研究） | 7B 权重 + 139K 数据（HF） |
| InfiniPot-V | NeurIPS 2025 | arXiv 备注 | ✅ aiha-lab/InfiniPot-V | 免训练 |
| DeltaS | 预印本 | — | ❌ 论文所给仓库为空 | 免训练 |
| SelectStream | **NeurIPS 2026** | arXiv 备注 + README | ✅ Haonan-Ge/selectstream（2026-09 发布） | 训练数据 Streamo-Instruct-465K（HF）；权重未核 |
| StreamingVLM | ICLR 2026 | arXiv 备注 | ✅ mit-han-lab/streaming-vlm（MIT） | 未核 |
| ShallowStream | 预印本 | — | ✅ CURRENTF/ShallowStream（MIT，有 src/） | 免训练 |
| StreamFlow | 预印本 | — | ❌ 未找到 | — |
| ProtoKV | ICML 2026 | arXiv 备注 | ⚠️ 官方 kaist-ina/ProtoKV 仅 README；一作个人仓库 lwx270901/ProtoKV 有代码 | 免训练 |
| MovieChat | CVPR 2024 | arXiv 备注 | ✅ rese1f/MovieChat（→wenhaochai/MovieChat，BSD-3） | 未核 |
| MA-LMM | CVPR 2024 | arXiv 备注 | ✅ boheumd/MA-LMM（MIT） | 未核 |
| Flash-VStream | 2406.08085 无会议；后续版 2506.23825 为 **ICCV 2025** | arXiv 备注 + README | ✅ IVGSZ/Flash-VStream（Apache-2.0） | 7B 权重（HF） |
| WeaveTime | **CVPR 2026** | arXiv 备注 | ✅ zhangyl4/weavetime | LoRA 权重（ModelScope） |
| VideoTree | **CVPR 2025** | arXiv 备注 | ✅ Ziyang412/VideoTree（MIT） | 免训练 |
| VideoAgent | ECCV 2024 | arXiv 备注 | ✅ YueFan1014/VideoAgent（Apache-2.0） | 免训练 |
| FlashBack | 预印本 | — | ❌ 原文称 will be announced later，GitHub 未搜到 | 免训练 |
| ReMem | 预印本 | — | ❌ 未找到 | 免训练 |
| SimpleStream | 预印本 | — | ✅ EvolvingLMMs-Lab/SimpleStream（无 LICENSE 文件） | 免训练 |
| S-EMBER | 预印本 | — | ✅ facebookresearch/S-EMBER | 数据 HF 门控，CC-BY-NC-4.0，含 3,141 个视频 |
| Dreamcatcher | 预印本（2026-11-24） | — | ❌ 仅项目页 jinxihe03/dreamcatcher（12-01 查） | 免训练 |
