# Self-Improving Code Harness

An autonomous code-editing/review agent running on an abliterated Qwen model (self-hosted vLLM, no API dependence). It edits your repo, reviews PRs, and — the special part — can rewrite its own prompts, tools and memory via gated self-improvement PRs (its own test suite must pass; you approve the merge).

## Quick start (the whole setup)

\`\`\`bash
curl -fsSL https://raw.githubusercontent.com/xuvictor04/Personal-Abliterated/main/install.sh | bash
\`\`\`

## What you get

| Mode | Command | What it does |
|---|---|---|
| Edit | \`python main.py "fix the failing tests in tests/api.py"\` | Reads, edits, runs tests, commits |
| Review | \`python main.py review\` | Pulls the GitHub PR and posts a review comment |
| Self-improve | \`python main.py self-improve\` | Agent improves its own harness; must pass its own tests; you merge the PR |

## Architecture

\`\`\`
vLLM (abliterated Qwen3-Coder-Next-REAP, cloud H100)  <-- OpenAI-compatible API
        |
harness/ (this repo — the agent's brain AND its own improvement target)
  main.py    entrypoint (chat / review / self-improve)
  agent.py   tool-calling loop
  tools.py   agent's hands: repo read/write/run/git/gh + harness_read/write/test
  prompts.py system prompts (agent-editable)
  memory.md  persistent cross-session memory (agent-editable)
  skills/    learned procedures (agent-editable)
  tests/     the self-improvement gate — PR discarded if these fail
\`\`\`

Self-improvement lives in \`self_improve.py\`: branch → agent edits itself → run tests →
discard on failure, PR on success. \`git log\` in this repo is the agent's evolution history.

## Requirements

- Python 3.10+ (harness) and an H100/A100 80GB-class GPU with ~70GB free disk (vLLM)
- Fine-tunable in \`config.yaml\`: model endpoint, target repo path, temperature, max steps
