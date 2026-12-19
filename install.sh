#!/usr/bin/env bash
# One-line installer for the self-improving harness.
# Usage: curl -fsSL https://github.com/xuvictor04/Personal-Abliterated.git/install.sh | bash
set -euo pipefail

REPO_URL="${REPO_URL:https://github.com/xuvictor04/Personal-Abliterated.git}"   # replaced at install time
TARGET="${HOME}/harness"

echo "=== [1/3] fetching harness repo ==="
command -v git >/dev/null || (apt update -qq && apt install -y -qq git)
git clone -q "$REPO_URL" "$TARGET" || { cd "$TARGET" && git pull -q; }
cd "$TARGET"

echo "=== [2/3] dependencies ==="
python3 -m venv .venv
./.venv/bin/pip install -q --upgrade pip
./.venv/bin/pip install -q -r requirements.txt

echo "=== [3/3] done. Next steps: ==="
cat <<'MSG'
1. Start the model server (cloud GPU box, ~60GB disk + H100):
   tmux new -s vllm -d 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     /root/vllm-env/bin/vllm serve ch2oma/qwen3-coder-next-reap192-uncensored \
     --served-model-name coder --max-model-len 65536 \
     --enable-prefix-caching --enable-auto-tool-choice \
     --tool-call-parser qwen3_coder --gpu-memory-utilization 0.90 \
     --host 0.0.0.0 --port 8000 2>&1 | tee /root/vllm.log'
   (first: python3 -m venv /root/vllm-env && /root/vllm-env/bin/pip install vllm)
2. Edit ~/harness/config.yaml -> set repo.workdir to your code repo
3. Test:   ~/harness/.venv/bin/python main.py "run 'ls -la' and describe the repo"
4. Modes:  main.py "<task>"  |  main.py review  |  main.py self-improve
MSG
