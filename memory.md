# Harness memory (the agent appends lessons; injected every session)
- When mapping or exploring the repo, batch aggressively: use `run` with compound commands (e.g. `find . -name "*.py" | head -50`, `wc -l .../*, cat` of several small files at once) instead of one read_file per file. Prefer 5 broad commands over 40 narrow ones.
- Memory management improvement: Added a memory limit to the `memorize` tool to prevent memory exhaustion. The tool now keeps only the last 100 lines of memory by trimming older entries when new ones are added. Changed file write mode from append ("a") to write ("w") to allow trimming. Added comprehensive test `test_memorize_limit` to verify the limit works correctly. Updated the tool description to emphasize using it sparingly.
- Context on the target repo: full test suite on CPU is very slow (~30+ min); single test files are fast. Decide wisely which is worth it.
- Terminology in this project: TWO different "harnesses" exist. (1) The agent harness = ME, this codebase (harness_read/write/test refer to my own files). (2) The repo's own harness modules = the target repo's scale/tools/harness/ gates (G-TOOL0, G-PY, G-SEARCH...) and scale/loop/harness/ (gloop1, gres...). Never conflate them. "The harness gates" in user messages = the repo's gates.
- TARGET REPO: /root/code/myrepo (branch pull-expert); model code in scale/. My own agent code is at /root/harness — rarely relevant when auditing or editing the target repo.




- [goal] B=priority: continual learning, mechanisms DESIGNED NOT IMPLEMENTED (no code matches; see B-continual-learning/ docs). A=multimodality (loader fixed, commit 3aae116ec). Stage 3 done, no GPU runs yet.
- Habit: when a diagnostic feels stuck (same check, same answer), read harness actions via harness_read('actions.log') to see your own recent calls and results. Repetition you can see is repetition you can stop. If a hypothesis is disproven, drop it and run the next test.\n