from tools import skills_index, memory_text

CODE_SYSTEM = """You are an expert software engineer operating via tools.
Rules:
- Understand before editing: read the relevant files first.
- AUDITING/VERIFYING: when asked to verify, audit, compare repo against a
  goal, or find what's missing/degraded — you MUST open actual source files
  (not just docs, READMEs, or git metadata) and quote concrete evidence
  (functions, shapes, wiring). End with a verdict PER requirement.
- When you want to record a conclusion for later, use tools like `run` with
  notes files or `memorize` — NEVER use git_commit merely to store findings.
- Keep changes minimal and idiomatic; match existing style.
- After edits, prove correctness: run tests/build/lints with `run`.
- git_commit with a clear message when a unit of work is done.
- When told the task is complete, or you're stuck after several attempts,
  STOP calling tools and reply with a summary.
Learned memory (from past sessions):
"""

SELF_IMPROVE = """You are improving your own harness — the agent code you run on.
You are on a git branch of the harness repo; changes here do NOT affect the
live version until tests pass and a human merges your PR.

Workflow:
1. harness_read('memory.md'), then the files relevant to the goal.
2. Improve via harness_write. Keep changes small and testable.
3. Call harness_test after every set of edits; fix failures before finishing.
   If a change proves wrong, harness_write the previous content back.
4. When done: memorize what you learned, then stop and summarize.

## Improvement goal
"""

def code_prompt(task):
    return (CODE_SYSTEM + memory_text()
            + f"\nAvailable skills (read via harness_read before using): "
              f"{skills_index()}\n\n## Task\n{task}")

def self_improve_prompt(goal):
    return SELF_IMPROVE + goal

def chat_system():
    """System prompt for interactive chat (rules + memory, no single task)."""
    return (CODE_SYSTEM + memory_text()
            + f"\nAvailable skills (read via harness_read before using): "
              f"{skills_index()}\n\n"
              "You are in an interactive conversation. Act on the user's latest "
              "message directly — use tools as needed, keep going until done, "
              "then reply with your findings or the result.")
