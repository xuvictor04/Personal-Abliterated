import json, re, subprocess, glob
from pathlib import Path

TOOLS, IMPL, CONTEXT = [], {}, {}

DESTRUCTIVE = re.compile(
    r"rm\s+-rf\s+(/|~|\$HOME)|shutdown|reboot|mkfs|:\(\)\{.*\};:")

def tool(name, desc, props, required):
    def deco(fn):
        TOOLS.append({"type": "function", "function": {
            "name": name, "description": desc,
            "parameters": {"type": "object",
                          "properties": props, "required": required}}})
        IMPL[name] = fn
        return fn
    return deco

MAX_TOOL_OUTPUT = 900000   # 1M-context model can afford real output

def _clip(text, limit=MAX_TOOL_OUTPUT):
    text = text or ""
    if len(text) <= limit:
        return text
    # keep the HEAD (exit code, first matches, structure) + honest marker
    half = limit // 2
    return (text[:half]
            + f"\n[...{len(text)-limit} chars clipped; "
            + f"use a narrower query or read specific lines...]"
            + text[-half:])

def _resolve(path):
    root = Path(CONTEXT["workdir"]).resolve()
    p = (root / path).resolve()
    p.relative_to(root)
    return p

@tool("read_file", "Read a file in the target repo (repo-relative path).",
      {"path": {"type": "string"}}, ["path"])
def read_file(path):
    return _clip(_resolve(path).read_text(errors="replace"))

@tool("write_file", "Create or overwrite a file. Write the COMPLETE final content.",
      {"path": {"type": "string"}, "content": {"type": "string"}},
      ["path", "content"])
def write_file(path, content):
    p = _resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"wrote {len(content)} bytes to {path}"

@tool("glob", "List files matching a glob pattern (e.g. 'src/**/*.py').",
      {"pattern": {"type": "string"}}, ["pattern"])
def glob_files(pattern):
    hits = glob.glob(str(_resolve(pattern)), recursive=True)
    return _clip("\n".join(map(str, hits[:200])) or "no matches")

@tool("run", "Run a shell command in the target repo (git, gh, python, pytest...).",
      {"command": {"type": "string"}}, ["command"])
def run(command):
    import sys as _sys, datetime as _dt
    print(f"[{ _dt.datetime.now().strftime('%H:%M:%S') }] running: {command[:100]}", flush=True)
    _t0 = _dt.datetime.now()
    if DESTRUCTIVE.search(command):
        return f"BLOCKED (looks destructive): {command}"
    _lg = _loopguard_check(command)
    if _lg is not None:
        print("  [loopguard] declining identical failed command", flush=True)
        return _lg
    try:
        r = subprocess.run(command, shell=True, cwd=CONTEXT["workdir"],
                           capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return "TIMEOUT after 900s"
    _dur = (_dt.datetime.now()-_t0).total_seconds()
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] done in {_dur:.0f}s", flush=True)
    _loopguard_record(command, "exit=%d" % r.returncode)
    _out = f"exit={r.returncode}\n{r.stdout}\n{r.stderr}"
    if r.returncode == 0 and not r.stdout.strip():
        _out += "[no output - command succeeded but printed nothing. "
        _out += "If this was a search, there were no matches.]"
    return _clip(_out)

@tool("git_commit", "Stage all changes in the target repo and commit.",
      {"message": {"type": "string"}}, ["message"])
def git_commit(message):
    return run(f"git add -A && git commit -m {json.dumps(message)}")

@tool("gh_pr", "Create a GitHub PR for the current branch. Use AFTER git_commit.",
      {"title": {"type": "string"}, "body": {"type": "string"},
       "base": {"type": "string"}}, ["title", "body"])
def gh_pr(title, body, base="main"):
    return run(f"gh pr create --title {json.dumps(title)} "
               f"--body {json.dumps(body)} --base {base}")

def _harness_resolve(path):
    root = Path(CONTEXT["harness_dir"]).resolve()
    p = (root / path).resolve()
    p.relative_to(root)
    return p

@tool("harness_write", "Edit the harness's OWN code/prompts (paths relative to "
      "harness root: prompts.py, tools.py, main.py, memory.md, skills/...). "
      "Use this to improve yourself.",
      {"path": {"type": "string"}, "content": {"type": "string"}},
      ["path", "content"])
def harness_write(path, content):
    p = _harness_resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"harness file written: {path}"

@tool("harness_read", "Read the harness's own files (memory.md, skills/*, "
      "prompts.py, tools.py...).",
      {"path": {"type": "string"}}, ["path"])
def harness_read(path):
    return _clip(_harness_resolve(path).read_text(errors="replace"))

@tool("harness_test", "Run the harness's own test suite. You MUST call this "
      "after any harness_write and fix failures before finishing.",
      {}, [])
def harness_test():
    try:
        r = subprocess.run(
            f"{CONTEXT['py']} -m pytest tests/ -x -q", shell=True,
            cwd=CONTEXT["harness_dir"], capture_output=True, text=True,
            timeout=600)
    except subprocess.TimeoutExpired:
        return "TIMEOUT after 600s"
    _dur = (_dt.datetime.now()-_t0).total_seconds()
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] done in {_dur:.0f}s", flush=True)
    _out = f"exit={r.returncode}\n{r.stdout}\n{r.stderr}"
    if r.returncode == 0 and not r.stdout.strip():
        _out += "[no output - command succeeded but printed nothing. "
        _out += "If this was a search, there were no matches.]"
    return _clip(_out)

@tool("memorize", "Persist a durable lesson/insight to harness memory. It is "
      "injected into your system prompt in every future session. "
      "Use sparingly to avoid memory exhaustion.",
      {"note": {"type": "string"}}, ["note"])
def memorize(note):
    memory_path = _harness_resolve("memory.md")
    lines = memory_path.read_text().splitlines(keepends=True) if memory_path.exists() else []
    # Keep only last 100 lines to prevent memory exhaustion
    if len(lines) >= 100:
        lines = lines[-99:]
    with memory_path.open("w") as f:
        for line in lines:
            f.write(line)
        f.write(f"- {note}\n")
    return "memorized"

@tool("add_skill", "Write a reusable skill file (markdown procedure) under "
      "skills/. Skills are listed in your system prompt; read one with "
      "harness_read('skills/<name>.md') before following it.",
      {"name": {"type": "string"}, "content": {"type": "string"}},
      ["name", "content"])
def add_skill(name, content):
    p = _harness_resolve(f"skills/{name}.md")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"skill saved: skills/{name}.md"

def execute(name, args):
    fn = IMPL.get(name)
    if not fn:
        return f"unknown tool {name}"
    try:
        return str(fn(**args))
    except Exception as e:
        return f"TOOL ERROR: {type(e).__name__}: {e}"

def skills_index():
    d = _harness_resolve("skills")
    files = sorted(f.stem for f in d.glob("*.md"))
    return ", ".join(files) if files else "none yet"

def memory_text():
    p = _harness_resolve("memory.md")
    return _clip(p.read_text()) if p.exists() else "(empty)"


# --- loopguard backstop: refuse re-running a command that just failed identically ---
_run_last = {"command": None, "failed": False}

def _loopguard_check(command):
    if _run_last["command"] == command and _run_last["failed"]:
        return ("[loopguard] This exact command just failed the same way. "
                "Re-running it unchanged will reproduce the same error. "
                "Instead: state why it failed, and read or edit the "
                "relevant file before executing again.")
    return None

def _loopguard_record(command, exit_line):
    _run_last["command"] = command
    _run_last["failed"] = ("exit=0" not in exit_line)
