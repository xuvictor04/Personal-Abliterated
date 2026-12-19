import json, sys
from llm import LLM
from tools import TOOLS, execute, CONTEXT

class Agent:
    def __init__(self, cfg, system_prompt, workdir):
        self.llm = LLM(cfg["llm"])
        self.max_steps = cfg.get("max_steps", 40)
        self.system = system_prompt
        CONTEXT["workdir"] = workdir
        CONTEXT["harness_dir"] = cfg["harness"]["dir"]
        CONTEXT["py"] = sys.executable

    def run(self, task):
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": task}]
        for _ in range(self.max_steps):
            msg = self.llm.chat(messages, TOOLS)
            if not msg.tool_calls:
                return msg.content
            messages.append({
                "role": "assistant", "content": msg.content,
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name,
                                            "arguments": tc.function.arguments}}
                               for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                print(f"  -> {tc.function.name}({str(args)[:120]})")
                messages.append({
                    "role": "tool", "tool_call_id": tc.id,
                    "content": execute(tc.function.name, args)})
        return "(max steps reached)"

    def run_conversation(self, messages):
        """Like run(), but keeps shared conversation history across turns."""
        messages.insert(0, {"role": "system", "content": self.system})
        for _ in range(self.max_steps):
            msg = self.llm.chat(messages, TOOLS)
            if not msg.tool_calls:
                return msg.content
            messages.append({
                "role": "assistant", "content": msg.content,
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name,
                                            "arguments": tc.function.arguments}}
                               for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                print(f"  -> {tc.function.name}({str(args)[:120]})")
                messages.append({
                    "role": "tool", "tool_call_id": tc.id,
                    "content": execute(tc.function.name, args)})
        return "(max steps reached)"

