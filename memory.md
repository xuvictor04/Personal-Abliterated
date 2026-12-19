# Harness memory (the agent appends lessons; injected every session)
- When mapping or exploring the repo, batch aggressively: use `run` with compound commands (e.g. `find . -name "*.py" | head -50`, `wc -l .../*, cat` of several small files at once) instead of one read_file per file. Prefer 5 broad commands over 40 narrow ones.
