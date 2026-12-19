#!/usr/bin/env bash
# Full-power launch: REAP-192-uncensored, 1M context via YaRN
tmux new -s vllm -d 'VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /root/vllm-env/bin/vllm serve ch2oma/qwen3-coder-next-reap192-uncensored \
  --served-model-name coder \
  --max-model-len 1048576 \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --gpu-memory-utilization 0.99 \
  --host 0.0.0.0 --port 8000 2>&1 | tee /root/vllm.log'
echo "server starting — weights download takes ~15-30min on a fresh pod; check: curl -s localhost:8000/v1/models"
