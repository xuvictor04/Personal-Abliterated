"""The single information path. All tool results pass through deliver().

Contracts (pinned by tests/test_contracts.py):
  - exit codes are honest (pipefail via bash)
  - empty successes are annotated
  - clipping keeps head+tail with an honest marker
  - nothing else transforms the content
"""
import subprocess

MAX_TOOL_OUTPUT = 900_000

def clip(text, limit=MAX_TOOL_OUTPUT):
    text = text or ""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (text[:half]
            + f"\n[...{len(text)-limit} chars clipped; narrow the query]"
            + text[-half:])

def shell_result(command, cwd, timeout=900):
    """Run a shell command. ALWAYS returns the honest, annotated result."""
    r = subprocess.run("set -o pipefail; " + command, shell=True,
                      executable="/bin/bash", cwd=cwd,
                      capture_output=True, text=True, timeout=timeout)
    out = f"exit={r.returncode}\n{r.stdout}\n{r.stderr}"
    if r.returncode == 0 and not r.stdout.strip():
        out += ("[no output - command succeeded but printed nothing. "
                "If this was a search, there were no matches.]")
    return clip(out)

def deliver(fn_result):
    """Wrap any tool's raw return value for the model. Single choke point."""
    if not isinstance(fn_result, str):
        fn_result = str(fn_result)
    if fn_result is None or fn_result.strip() == "":
        fn_result = "[no output from tool]"
    return clip(fn_result)
