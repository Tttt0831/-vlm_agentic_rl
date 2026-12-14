#!/bin/bash
#SBATCH -J rekv_qaego4d
#SBATCH -p cluster02
#SBATCH --gres=gpu:a6000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH -o /projects/haiqian001/vlm_agentic_rl/logs/%x_%j.out
# Faithful reproduction of ReKV (internal retrieval) on QAEgo4D-MC test, LLaVA-OV-7B.
# Command copied from the ReKV README; target accuracy 56.0 (paper Table 2/4).
set -euo pipefail
export HF_HOME=/projects/_hdd/haiqian001/hf_cache
export PATH=/projects/haiqian001/envs/rekv/bin:/projects/haiqian001/envs/media/bin:$PATH
export TRITON_CACHE_DIR=/projects/haiqian001/caches/triton
cd /projects/haiqian001/vlm_agentic_rl/code/ReKV
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch,transformers;print('torch',torch.__version__,'tf',transformers.__version__,torch.cuda.device_count())"
python -m video_qa.run_eval \
  --num_chunks 2 \
  --model llava_ov_7b \
  --dataset qaego4d \
  --sample_fps 0.5 \
  --n_local 15000 \
  --retrieve_size 64
