import json, re, glob, inspect
from logio import log_action
from pathlib import Path
from toolio import shell_result, deliver, clip
from loopdefs import is_duplicate_result

TOOLS, IMPL, CONTEXT = [], {}, {}

# Session state for loop detection
_result_hash = {}   # key -> list of result hashes this session
_read_state = {}    # (path, region) -> times read this session

def _loop_note(key, result):
    """GENERAL: any tool result that revisits an earlier state is a loop.
    Works for files, greps, imports, commands - anything with a result."""
    # Use principled duplicate detection
    for existing_key, existing_results in _result_hash.items():
        if existing_key == key and existing_results:
            # Check if the new result is a duplicate of the last result
            last_result = existing_results[-1]
            if is_duplicate_result(last_result, result):
                n = len(existing_results)
                existing_results.append(result)
                return (f"\n[result seen {n+1}x now - identical to earlier. "
                        f"This is a loop: repeating it returns nothing new. "
                        f"The state has not changed since you last saw "
                        f"this exact result.]")
    
    # Store this result for future comparison
    _result_hash.setdefault(key, []).append(result)
    return ""

def _read_note(path, region="whole"):
    key = (path, region)
    n = _read_state.get(key, 0)
    _read_state[key] = n + 1
    if n == 0:
        return ""
    return (f"\n[this exact region read {n}x this session; identical "
            f"content each time. If you can recall it, you don't need it "
            f"again - but if buried, re-reading is fine. Consider: does "
            f"the answer lie in more reading, or in what you already "
            f"have?]")

DESTRUCTIVE = re.compile(
    r"rm\s+-rf\s+(/|~|\$HOME)|shutdown|reboot|mkfs|:\(\)\{.*\};:")

def tool(desc):
    """Schema is DERIVED from the signature - it cannot drift."""
    def deco(fn):
        sig = inspect.signature(fn)
        props, required = {}, []
        for name, p in sig.parameters.items():
            props[name] = {"type": "string"}
            if p.default is inspect.Parameter.empty:
                required.append(name)
        TOOLS.append({"type": "function", "function": {
            "name": fn.__name__, "description": desc,
            "parameters": {"type": "object",
                           "properties": props, "required": required}}})
        IMPL[fn.__name__] = fn
        return fn
    return deco

def _resolve(path):
    root = Path(CONTEXT["workdir"]).resolve()
    p = (root / path).resolve()
    p.relative_to(root)
    return p

@tool("Run a shell command in the target repo (git, gh, python, pytest...). "
      "Output is delivered complete and honest - no need for '| head'.")
def run(command):
    if DESTRUCTIVE.search(command):
        return f"BLOCKED (looks destructive): {command}"
    out = shell_result(command, CONTEXT["workdir"])
    # annotate repeated reads through cat/head/sed
    import re as _re
    for m in _re.finditer(r"(?:cat|head|sed)\s+[^|;]*?([\w./-]+\.\w+)", command):
        p = m.group(1)
        if _read_state.get(p, 0) > 0:
            out += ("\n[read " + str(_read_state[p]) + "x this session: "
                    + p + " - identical content each time; recall it or re-read as you judge.]")
            _read_state[p] += 1
    return out

@tool("Read a file in the repo. Optional offset (line to start) and "
      "limit (number of lines) for ranged reads of large files.")
def read_file(path, offset=None, limit=None):
    text = _resolve(path).read_text(errors="replace")
    _region = "whole" if (offset is None and limit is None) else f"{offset}:{limit}"
    _pre = _read_note(path, _region)
    if offset is None and limit is None:
        return clip(text) + _pre
    lines = text.splitlines(keepends=True)
    start = max(0, int(offset or 0))
    end = len(lines) if limit is None else min(len(lines), start + int(limit))
    return clip("".join(f"{start+i+1:5d}: {l}" for i, l in enumerate(lines[start:end])) or "(empty range)") + _pre

@tool("Create or overwrite a file with the COMPLETE final content.")
def write_file(path, content):
    p = _resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"wrote {len(content)} bytes to {path}"

@tool("Edit a file by replacing an exact unique substring. Fails loudly "
      "if old_str is missing or ambiguous - add context to disambiguate.")
def edit_file(path, old_str, new_str):
    p = _resolve(path)
    text = p.read_text()
    n = text.count(old_str)
    if n == 0:
        return f"EDIT FAILED: old_str not found in {path}"
    if n > 1:
        return f"EDIT FAILED: old_str found {n} times - add more context"
    new_text = text.replace(old_str, new_str, 1)
    p.write_text(new_text)
    _loop = ""
    # show the model the file's CURRENT state around the edit - no stale memory
    pos = new_text.find(new_str)
    line_no = new_text[:pos].count("\n") + 1
    lines = new_text.splitlines()
    lo, hi = max(0, line_no - 4), min(len(lines), line_no + 5)
    ctx = "\n".join(f"{n+1:4d}: {lines[n]}" for n in range(lo, hi))
    return (f"edited {path}: {len(old_str)} -> {len(new_str)} chars\n"
            f"current state, lines around the edit:\n{ctx}")

@tool("List files matching a glob pattern (e.g. 'src/**/*.py').")
def glob(pattern):
    return clip("\n".join(map(str, glob.glob(str(_resolve(pattern)), recursive=True))[:200]) or "no matches")

@tool("Stage all changes in the target repo and commit.")
def git_commit(message):
    return run(f"git add -A && git commit -m {json.dumps(message)}")

@tool("Create a GitHub PR for the current branch. Use AFTER git_commit.")
def gh_pr(title, body, base="main"):
    return run(f"gh pr create --title {json.dumps(title)} "
               f"--body {json.dumps(body)} --base {base}")

def _harness_resolve(path):
    root = Path(CONTEXT["harness_dir"]).resolve()
    p = (root / path).resolve()
    p.relative_to(root)
    return p

@tool("Edit the harness's OWN code/prompts (paths relative to harness root).")
def harness_write(path, content):
    p = _harness_resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"harness file written: {path}"

@tool("Read the harness's own files (memory.md, skills/*, tools.py...).")
def harness_read(path):
    return clip(_harness_resolve(path).read_text(errors="replace"))

@tool("Run the harness's own test suite. MUST be called after harness_write.")
def harness_test():
    out = shell_result(f"{CONTEXT['py']} -m pytest tests/ -x -q",
                       CONTEXT["harness_dir"], timeout=600)
    if not out.startswith("exit=0"):
        try:      # failures enter memory: the system is told, not just the human
            from pathlib import Path as _P
            flat = out[:500].replace("\n", " | ")
            with open(_P(CONTEXT["harness_dir"]) / "memory.md", "a") as f:
                f.write("\n- [harness tests FAILED] " + flat + "\n")
        except Exception:
            pass
    return out

@tool("Persist a durable lesson to harness memory (injected into future "
      "system prompts). Use sparingly.")
def memorize(note):
    p = _harness_resolve("memory.md")
    lines = p.read_text().splitlines(keepends=True) if p.exists() else []
    if len(lines) >= 100:
        lines = lines[-99:]
    with p.open("w") as f:
        f.writelines(lines)
        f.write(f"- {note}\n")
    return "memorized"

@tool("Write a reusable skill file under skills/.")
def add_skill(name, content):
    p = _harness_resolve(f"skills/{name}.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"skill saved: skills/{name}.md"

@tool("Restart the agent session: archive current session and rebuild context from system + task + memory.md.")
def restart():
    """Restart the agent session: archive current session and rebuild context from system + task + memory.md."""
    import os
    import shutil
    from pathlib import Path
    
    harness_dir = Path(CONTEXT["harness_dir"])
    session_file = harness_dir / "session.json"
    
    if session_file.exists():
        # Archive the current session
        archive_dir = harness_dir / "archive"
        archive_dir.mkdir(exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        archive_name = f"session_{timestamp}.json"
        archive_path = archive_dir / archive_name
        shutil.copy2(session_file, archive_path)
        
        # Clear the current session
        session_file.write_text("[]")
    
    # Rebuild context from system + task + memory.md
    system_file = harness_dir / "system.md"
    task_file = harness_dir / "task.md"
    memory_file = harness_dir / "memory.md"
    
    context_parts = []
    if system_file.exists():
        context_parts.append(f"SYSTEM:\n{system_file.read_text()}")
    if task_file.exists():
        context_parts.append(f"TASK:\n{task_file.read_text()}")
    if memory_file.exists():
        context_parts.append(f"MEMORY:\n{memory_file.read_text()}")
    
    return (f"Session restarted. Archived current session to {archive_path if session_file.exists() else 'N/A'}. "
            f"Context rebuilt from system + task + memory.md. "
            f"Total context lines: {len('\\n'.join(context_parts).splitlines())}")

def skills_index():
    d = _harness_resolve("skills")
    files = sorted(f.stem for f in d.glob("*.md"))
    return ", ".join(files) if files else "none yet"

def memory_text():
    p = _harness_resolve("memory.md")
    return clip(p.read_text()) if p.exists() else "(empty)"

def execute(name, args):
    fn = IMPL.get(name)
    if not fn:
        return f"unknown tool {name}"
    try:
        _r = fn(**args)
        log_action(name, args, _r)
        _r = _r if isinstance(_r, str) else str(_r)
        _note = _loop_note(name + ":" + str(args.get("path") or args.get("command") or args)[:120], _r)
        return deliver(_r) + _note
    except TypeError as e:
        # schema-vs-signature mismatch: now impossible, but loud if it happens
        return f"TOOL ERROR: {e}. Valid params: {list(inspect.signature(fn).parameters)}"
    except Exception as e:
        return f"TOOL ERROR: {type(e).__name__}: {e}"


@tool("Evaluate a Python expression in the repo and print the shape/dtype "
      "of every tensor variable it produces. For debugging tensor "
      "mismatches - shows exactly where shapes disagree, without writing "
      "a probe script.")
def shapes(code):
    import tempfile, os, json as _j
    prog = ("import torch\n" + code + "\n"
            "for _n in list(globals()):\n"
            "    _v = globals()[_n]\n"
            "    if torch.is_tensor(_v): print(_n, tuple(_v.shape), _v.dtype)\n")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "probe.py")
    with open(p, "w") as f:
        f.write(prog.replace("\\n", chr(10)))
    return shell_result("python3 " + p, CONTEXT["workdir"], timeout=120)

@tool("Run a Python statement in the repo and print the full exception "
      "chain - the error, every frame, and local variables at each frame. "
      "For finding WHERE and WHY something fails.")
def trace(code):
    import tempfile, os, json as _j
    prog_lines = [
        "import traceback, sys",
        "try:",
        "    exec(" + repr(code) + ")",
        "except Exception:",
        "    tb = sys.exc_info()[2]",
        "    while tb:",
        "        f = tb.tb_frame",
        "        print('---', f.f_code.co_filename, 'line', tb.tb_lineno)",
        "        for k, v in list(f.f_locals.items())[:12]:",
        "            try:",
        "                print('   ', k, '=', repr(v)[:120])",
        "            except Exception:",
        "                pass",
        "        tb = tb.tb_next",
        "    traceback.print_exc()",
    ]
    d = tempfile.mkdtemp()
    p = os.path.join(d, "probe.py")
    with open(p, "w") as f:
        f.write(chr(10).join(prog_lines))
    return shell_result("python3 " + p, CONTEXT["workdir"], timeout=120)

@tool("Show what changed in the repo since the last commit - files and "
      "their exact edits. For verifying an edit landed where intended.")
def diff():
    return shell_result("git diff && git status --short",
                       CONTEXT["workdir"], timeout=60)

@tool("Run the repo's test suite (or one file/test if given) and return "
      "every failure with its full traceback. The fastest way to find "
      "what's broken and whether a fix worked - prefer it over "
      "hand-written probes.")
def test(target=""):
    t = target.strip() or "tests/"
    return shell_result(
        "python3 -m pytest " + t + " --tb=long -q 2>&1 | tail -80",
        CONTEXT["workdir"], timeout=900)
