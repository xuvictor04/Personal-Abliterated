import json, subprocess, sys, time
from agent import Agent
from prompts import self_improve_prompt

def _sh(cmd, cwd):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

def self_improve(cfg, goal):
    hdir = cfg["harness"]["dir"]
    branch = f"self-improve/{time.strftime('%Y%m%d-%H%M%S')}"
    code, out = _sh(f"git checkout -b {branch}", hdir)
    if code != 0:
        code, out = _sh("git checkout -b main", hdir)
        code, out = _sh(f"git checkout -b {branch}", hdir)
    agent = Agent(cfg, self_improve_prompt(goal), workdir=hdir)
    summary = agent.run(self_improve_prompt(goal))
    code, out = _sh(f"{sys.executable} -m pytest tests/ -x -q", hdir)
    if code != 0:
        print("self-improvement failed tests; discarding branch.\n" + out)
        _sh("git checkout main && git branch -D " + branch, hdir)
        return summary + "\n\n[tests failed — changes discarded]"
    msg = json.dumps(f"self-improvement: {goal[:120]}")
    _sh(f"git add -A && git commit -m {msg}", hdir)
    code, out = _sh(
        f"gh pr create --title '[harness] self-improvement' "
        f"--body {json.dumps(summary)} --base main", hdir)
    print(out)
    return summary
