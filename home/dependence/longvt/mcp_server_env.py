"""LongVT crop_video MCP 服务端的包装：lmms-eval 用 `python <path>` 启动 MCP 服务端且不传环境变量
（mcp stdio 客户端只传 HOME/PATH 等少数变量），导致 DECORD_EOF_RETRY_MAX 退回默认 10240，
decord 读某些视频结尾失败后 qwen-vl-utils 退回 torchvision 整段原分辨率解码 → 作业 1748467 OOM。
这里先设环境变量，再原样运行 LongVT 官方服务端（不改其代码）。"""
import os
import runpy
import sys

os.environ['DECORD_EOF_RETRY_MAX'] = '409600'
os.environ['FORCE_QWENVL_VIDEO_READER'] = 'decord'   # 禁止退回 torchvision 整段解码；decord 再失败则本次工具调用报错（官方流程同样把工具错误回传给模型）
os.environ['QWENVL_DECODE_MAX_LONG'] = '896'   # 2026-11-24：4K 视频解码时降到长边 896（见 qwen_vl_utils 补丁）
os.environ.setdefault('HF_HOME', '/projects/_hdd/haiqian001/hf_cache')
SERVER = '/projects/haiqian001/vlm_agentic_rl/code/LongVT/examples/video_tools/mcp_server.py'
sys.argv = [SERVER] + sys.argv[1:]
sys.path.insert(0, os.path.dirname(SERVER))
runpy.run_path(SERVER, run_name='__main__')
