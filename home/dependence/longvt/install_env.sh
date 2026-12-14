#!/bin/bash
# LongVT 评测环境：vLLM 0.12.0（README 指定）+ lmms-eval（async_openai + MCP 工具调用）+ crop_video 服务端依赖。
# 只用于推理/评测，不装训练依赖（verl/megatron）。
set -euo pipefail
export UV_CACHE_DIR=/projects/haiqian001/caches/uv
export PIP_CACHE_DIR=/projects/haiqian001/caches/pip
export TMPDIR=/projects/haiqian001/caches/tmp
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$TMPDIR"
ENV=/projects/haiqian001/envs/longvt
SRC=/projects/haiqian001/vlm_agentic_rl/code

uv venv --python 3.11 "$ENV"
export VIRTUAL_ENV="$ENV"; export PATH="$ENV/bin:$PATH"

uv pip install "vllm==0.12.0"
# lmms-eval：先拉源码以便核对 async_openai 是否支持 mcp_server_path
[ -d "$SRC/lmms-eval" ] || git clone -q https://github.com/EvolvingLMMs-Lab/lmms-eval.git "$SRC/lmms-eval"
(cd "$SRC/lmms-eval" && git log -1 --format="lmms-eval %h %cd")
uv pip install -e "$SRC/lmms-eval"
# crop_video MCP 服务端依赖（版本取自 LongVT requirements_reproduce.txt）
uv pip install "fastmcp==2.11.0" "mcp==1.12.1" "qwen-vl-utils==0.0.11" "decord==0.6.0" opencv-python-headless av

python -c "import vllm,torch,transformers;print('vllm',vllm.__version__,'torch',torch.__version__,'tf',transformers.__version__,'cuda',torch.version.cuda)"
python -c "import torch;print('arch list',torch.cuda.get_arch_list() if hasattr(torch.cuda,'get_arch_list') else 'n/a')"
python -c "import lmms_eval,fastmcp,qwen_vl_utils;print('lmms_eval ok, fastmcp',fastmcp.__version__)"
echo INSTALL_DONE
