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

def _diagnose(stderr):
    """Restate the error's own anchors - file, line, symbol - as the
    highlighted fact. No interpretation, no next steps: the model reads
    the error's words; the model decides what they mean."""
    import re as _re
    if not stderr or not stderr.strip():
        return ""
    lines = [l for l in stderr.strip().splitlines() if l.strip()]
    if not lines:
        return ""
    # the error line and the last frame - the two most actionable anchors
    err_line = next((l for l in reversed(lines)
                     if _re.match(r"^\w+Error", l)), lines[-1])
    frame = next((l for l in reversed(lines)
                  if _re.search(r'File "[^"]+", line \d+', l)), "")
    m = _re.search(r'File "([^"]+)", line (\d+)', frame)
    loc = f" at {m.group(1)}:{m.group(2)}" if m else ""
    return (f"\n[the error{loc}: {err_line.strip()[:300]}]")

def shell_result(command, cwd, timeout=900):
    """Run a shell command. ALWAYS returns the honest, annotated result."""
    r = subprocess.run("set -o pipefail; " + command, shell=True,
                      executable="/bin/bash", cwd=cwd,
                      capture_output=True, text=True, timeout=timeout)
    out = f"exit={r.returncode}\n{r.stdout}\n{r.stderr}"
    if r.returncode != 0 and not r.stdout.strip() and not r.stderr.strip() \
            and any(w in command for w in ("grep", "find", "ls ", "ls\n")):
        out += ("\n[command failed with NO output. For a search this means "
                "NOT FOUND: the pattern/method does not exist in that file "
                "or path - the premise of the search may be wrong. Vary it: "
                "search the whole repo, a different pattern, or read the file.]")
    if r.returncode == 0 and not r.stdout.strip():
        out += ("[no output - command succeeded but printed nothing. "
                "If this was a search, there were no matches.]")
    out += _diagnose(r.stderr)
    return clip(out)

def deliver(fn_result):
    """Wrap any tool's raw return value for the model. Single choke point."""
    if not isinstance(fn_result, str):
        fn_result = str(fn_result)
    if fn_result is None or fn_result.strip() == "":
        fn_result = "[no output from tool]"
    return clip(fn_result)
