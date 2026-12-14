#!/bin/bash
#SBATCH -J longvt_vmmmu
#SBATCH -p cluster02
#SBATCH --gres=gpu:l40:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=2-00:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# LongVT 复现：VideoMMMU 三子集（adaptation/comprehension/perception），工具调用版 video_mmmu_reasoning_tool。
# 按官方 examples/eval/run_eval.sh 的设置（vLLM 0.12.0 + 官方 chat template + hermes 工具解析 + lmms-eval async_openai + MCP crop_video；
# fps=1，max_pixels=224²），差别：2 卡 DP（官方 8 卡）、不开 LLM 评委（官方 Qwen3-235B，只在规则判错时复核 → 我们报 [下界, 上界]）。
# 11-23 修复：MCP 服务端经 mcp_server_env.py 包装以继承 DECORD_EOF_RETRY_MAX；禁止 torchvision 回退；--use_cache 断点续跑。
# 11-23 二次修复：6000 Ada 只有 45GB（L40S 48GB），0.85 时 KV 只剩 4.77GiB < 128k 所需 6.84GiB → 默认改 0.92（GPU_UTIL 可覆盖）。
# 环境变量：CKPT（默认 LongVT-RL）、TAG、MAXF（默认 768 = 论文 dense 设置 / RL）、LIMIT（每子集题数，冒烟用）。
set -euo pipefail
HUB=/projects/_hdd/haiqian001/hf_cache/hub
CKPT=${CKPT:-$(ls -d $HUB/models--longvideotool--LongVT-RL/snapshots/*/ | head -1)}
TAG=${TAG:-rl}
MAXF=${MAXF:-768}
LIMIT=${LIMIT:-}
TASKS=${TASKS:-video_mmmu_reasoning_tool}   # 可拆成 video_mmmu_{adaptation,comprehension,perception}_reasoning_tool 分别跑
ENV=/projects/haiqian001/envs/longvt
LV=/projects/haiqian001/vlm_agentic_rl/code/LongVT
OUT=/projects/haiqian001/vlm_agentic_rl/dependence/longvt/repro/${TAG}_f${MAXF}${LIMIT:+_lim$LIMIT}/${TASKS}
LOGD=/projects/haiqian001/vlm_agentic_rl/logs
mkdir -p "$OUT"

export PATH=$ENV/bin:$PATH
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export VLLM_CACHE_ROOT=/projects/haiqian001/caches/vllm
export XDG_CACHE_HOME=/projects/haiqian001/caches/xdg
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton_longvt
export TORCHINDUCTOR_CACHE_DIR=/projects/haiqian001/caches/inductor
export PYTHONPATH=$LV:${PYTHONPATH:-}
export USE_LLM_JUDGE=False
export DECORD_EOF_RETRY_MAX=409600
export FORCE_QWENVL_VIDEO_READER=decord   # 客户端读全局视频也禁止退回 torchvision 整段解码（作业 1748467 因此 OOM）
export OPENAI_API_KEY=EMPTY
# --use_cache 的 SQLite 不能放网络盘；集群 /tmp 也在 CephFS 上，只有 /dev/shm 是本地（作业 1752798 因此失败）。
export LMMS_LOCAL_CACHE=/dev/shm/lmms_cache_${SLURM_JOB_ID}
export LMMS_CACHE_CHECKPOINT_INTERVAL=20   # 默认 256 条才同步一次到 $OUT/response_cache，改成每 20 条
mkdir -p $LMMS_LOCAL_CACHE
# 11-23 第三次 OOM（1752819，128GB，无 decord 报错，约 1.7GB/请求持续增长）：限制 glibc 分配区 + 关 vLLM 多模态预处理缓存，并按进程记录内存。
export MALLOC_ARENA_MAX=2
export QWENVL_DECODE_MAX_LONG=896   # 11-24 第五次 OOM（1753744）：26 个 4K 视频按原分辨率解码，单客户端 85GB；已给 qwen_vl_utils 打补丁
MEMLOG=$LOGD/longvt_mem_${SLURM_JOB_ID}.log
( while true; do echo "=== $(date -u +%H:%M:%S) total_rss_GB=$(ps -u $USER -o rss= | awk '{s+=$1} END {printf "%.1f", s/1048576}')"; \
    ps -u $USER -o pid,rss,etime,args --sort=-rss | awk 'NR>1 && NR<=13 {printf "%8s %7.1fGB %10s %s\n", $1, $2/1048576, $3, substr($0, index($0,$4), 140)}'; sleep 60; done ) > $MEMLOG 2>&1 &
MPID=$!
PORT=$((8100 + SLURM_JOB_ID % 800))
export OPENAI_API_BASE=http://127.0.0.1:$PORT/v1

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'tf',transformers.__version__)"
echo "CKPT=$CKPT TAG=$TAG MAXF=$MAXF LIMIT=${LIMIT:-none} PORT=$PORT OUT=$OUT"

vllm serve "$CKPT" --served-model-name longvt \
  --chat-template $LV/examples/eval/tool_call_qwen2_5_vl.jinja --tool-call-parser hermes --enable-auto-tool-choice \
  --trust-remote-code --data-parallel-size 2 --gpu-memory-utilization ${GPU_UTIL:-0.92} --port $PORT --mm-processor-cache-gb ${MM_CACHE_GB:-0} \
  > $LOGD/longvt_vllm_${SLURM_JOB_ID}.log 2>&1 &
VPID=$!
trap 'kill $VPID $MPID 2>/dev/null || true; rm -rf /dev/shm/lmms_cache_${SLURM_JOB_ID}' EXIT

for i in $(seq 1 120); do
  if python -c "import urllib.request,sys;urllib.request.urlopen('http://127.0.0.1:$PORT/health',timeout=5)" 2>/dev/null; then echo "vLLM ready after $((i*10))s"; break; fi
  if ! kill -0 $VPID 2>/dev/null; then echo "vLLM died"; tail -n 60 $LOGD/longvt_vllm_${SLURM_JOB_ID}.log; exit 1; fi
  sleep 10
done

cd $LV
date
accelerate launch --num_processes=2 --main_process_port $((PORT + 1000)) -m lmms_eval \
  --model async_openai \
  --model_args model_version=longvt,mcp_server_path=/home/haiqian001/vlm_agentic_rl/dependence/longvt/mcp_server_env.py,fps=1,max_frames=$MAXF,max_pixels=50176,base_url=$OPENAI_API_BASE,api_key=EMPTY,num_cpus=1,timeout=12000,is_qwen3_vl=False \
  --tasks $TASKS --batch_size 1 --log_samples --log_samples_suffix ${TAG} \
  --output_path "$OUT" --use_cache "$OUT/response_cache" --include_path $LV/lmms_eval_tasks ${LIMIT:+--limit $LIMIT}
date
