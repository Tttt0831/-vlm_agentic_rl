# 上游代码（未整份上传）

| 目录 | 上游 | 提交 | 我们的改动 |
|---|---|---|---|
| code/ReKV | https://github.com/Becomebright/ReKV.git | 5a17285d5e | 已跟踪文件改动见 patches/ReKV.diff |
| code/LiveVLM | https://github.com/sjtu-zhao-lab/LiveVLM.git | 8b84be84ea | 新增：benchmarks/mlvu/outputs/、benchmarks/qaego4d/ |
| code/LongVT | https://github.com/EvolvingLMMs-Lab/LongVT.git | 08d755b973 | 无 |
| code/lmms-eval | https://github.com/EvolvingLMMs-Lab/lmms-eval.git | 776c61623d | 无 |
| code/ReKV_dep | https://github.com/Becomebright/ReKV.git | 5a17285d5e | 已跟踪文件改动见 patches/ReKV_dep.diff；新增：data、model_zoo、stage1/、video_qa/dep_diag_vqa.py |

ReKV_dep = ReKV 的副本加我们的诊断与第 1 阶段训练代码，已整份上传（code/ReKV_dep，不含指向数据与模型的软链接）。
LiveVLM 新增的 benchmarks/qaego4d 适配脚本与 MLVU 输出已上传到 code/LiveVLM_extra/。
主目录 third_party/ 下的 ReKV（5a17285）、LiveVLM（8b84be8）是上游原样副本，未上传。
longvt 环境里对 qwen_vl_utils 的补丁（解码长边≤896）记在 home/dependence/longvt/ 与 home/repro/RESULTS.md。
