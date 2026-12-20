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
    """Extract the actionable fact from a Python traceback and attach
    the next step. Facts, not commands - the model reads its results."""
    import re
    lines = stderr.strip().splitlines()
    notes = []
    for i, l in enumerate(lines):
        if l.startswith("TypeError:") and "unexpected keyword" in l:
            m = re.search(r"(\w+)\.__init__\(\)", l)
            kw = re.search(r"argument '(\w+)'", l)
            if m:
                notes.append(
                    f"[diagnosis: {m.group(1)} does not accept that parameter. "
                    f"Next step: grep -n 'class {m.group(1)}' and read its "
                    f"__init__ signature; align the caller with the signature "
                    f"or add the parameter.]")
        elif l.startswith("AttributeError:"):
            m = re.search(r"object has no attribute '(\w+)'", l)
            if m:
                notes.append(
                    f"[diagnosis: something lacks .{m.group(1)}. Next step: "
                    f"grep -n 'def {m.group(1)}' or '.{m.group(1)}' in the file "
                    f"from the traceback's last frame; either the attribute is "
                    f"set in the wrong class or never initialized.]")
        elif l.startswith("ImportError:") or l.startswith("ModuleNotFoundError:"):
            notes.append(
                "[diagnosis: import failure. Next step: check the module path "
                "exists and the name is exact - do NOT re-run the import "
                "before fixing something.]")
        elif "subscript" in l and "size" in l:
            notes.append(
                "[diagnosis: einsum/tensor shape mismatch. Next step: print "
                "the shapes of each operand at the failing line before "
                "changing code.]")
        elif l.startswith("AssertionError:") or l.startswith("AssertionError"):
            notes.append(
                "[diagnosis: assertion failed. Next step: re-read the exact "
                "assertion text and the values it compares before editing.]")
    if notes:
        return "\n" + "".join(sorted(set(notes)))
    return ""

def shell_result(command, cwd, timeout=900):
    """Run a shell command. ALWAYS returns the honest, annotated result."""
    r = subprocess.run("set -o pipefail; " + command, shell=True,
                      executable="/bin/bash", cwd=cwd,
                      capture_output=True, text=True, timeout=timeout)
    out = f"exit={r.returncode}\n{r.stdout}\n{r.stderr}"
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
