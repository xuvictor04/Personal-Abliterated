import sys, yaml
from agent import Agent
from prompts import code_prompt
from tools import CONTEXT
from self_improve import self_improve

cfg = yaml.safe_load(open("config.yaml"))

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "chat"
    if mode not in ("chat", "review", "self-improve"):
        sys.argv.insert(1, "chat")
        mode = "chat"
    if mode == "self-improve":
        goal = " ".join(sys.argv[2:]) or (
            "Read memory.md, find the most valuable gap in your own prompts "
            "or tools based on lessons learned, and improve it.")
        print(self_improve(cfg, goal))
        return
    task = " ".join(sys.argv[2:])
    if mode == "review":
        task = ("Review the current GitHub PR in the target repo: run "
                "`gh pr diff` and `gh pr view` to see it. Analyze "
                "correctness, security and style. Post your review with "
                "`gh pr comment <num> --body-file <file>`.\n" + task)
    agent = Agent(cfg, "", cfg["repo"]["workdir"])
    print(agent.run(code_prompt(task)))

if __name__ == "__main__":
    main()
