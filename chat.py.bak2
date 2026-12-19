"""Interactive chat: the agent keeps full session memory between turns."""
import yaml
from agent import Agent
from prompts import chat_system

cfg = yaml.safe_load(open("config.yaml"))
print("Harness chat — 'exit' or Ctrl+C to leave. Repo:", cfg["repo"]["workdir"])
agent = Agent(cfg, "", cfg["repo"]["workdir"])
agent.system = chat_system()   # set after Agent registers harness_dir
messages = []

while True:
    try:
        user = input("\nyou> ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nbye"); break
    if not user:
        continue
    if user == "exit":
        print("bye"); break
    if len(messages) > 40:          # keep context from growing forever
        messages = messages[-40:]
    print()
    reply = agent.run_conversation(messages)
    if reply:
        print(reply)
