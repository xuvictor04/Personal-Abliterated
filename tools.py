import json, re, glob, inspect
from logio import log_action
from pathlib import Path
from toolio import shell_result, deliver, clip

TOOLS, IMPL, CONTEXT = [], {}, {}
_read_state = {}   # path -> times read this session

def _read_note(path):
    n = _read_state.get(path, 0)
    _read_state[path] = n + 1
    if n == 0:
        return ""
    return (f"\n[already read {n}x this session - the content above is "
            f"identical to what you have. Do not re-read; use what you "
            f"have or take a different action.]")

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
            out += ("\n[already read " + str(_read_state[p]) + "x this session: "
                    + p + " - identical content. Do not re-read.]")
            _read_state[p] += 1
    return out

@tool("Read a file in the repo. Optional offset (line to start) and "
      "limit (number of lines) for ranged reads of large files.")
def read_file(path, offset=None, limit=None):
    text = _resolve(path).read_text(errors="replace")
    _pre = _read_note(path)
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
    p.write_text(text.replace(old_str, new_str, 1))
    return f"edited {path}: {len(old_str)} -> {len(new_str)} chars"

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
    return shell_result(f"{CONTEXT['py']} -m pytest tests/ -x -q",
                        CONTEXT["harness_dir"], timeout=600)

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
        return deliver(_r)
    except TypeError as e:
        # schema-vs-signature mismatch: now impossible, but loud if it happens
        return f"TOOL ERROR: {e}. Valid params: {list(inspect.signature(fn).parameters)}"
    except Exception as e:
        return f"TOOL ERROR: {type(e).__name__}: {e}"
