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


    # rough token estimate: chars/4
    def _tokens(self, messages):
        return sum(len(str(m.get("content") or "")) for m in messages) // 4

    def _trim(self, messages):
        """Keep system + first user + recent turns under the context budget."""
        budget = 50000  # tokens; leaves room for reply under 65536 limit
        if self._tokens(messages) <= budget:
            return messages
        system = [m for m in messages if m["role"] == "system"]
        first_user = [m for m in messages if m["role"] == "user"][:1]
        rest = [m for m in messages if m not in system + first_user]
        # drop from the oldest until we fit, keeping pairs intact
        while rest and self._tokens(system + first_user + rest) > budget:
            rest = rest[2:]  # drop one assistant+tool pair (coarse but safe-ish)
        trimmed = system + first_user + rest
        if trimmed != messages:
            print(f"  [context trimmed {len(messages)-len(trimmed)} msgs]")
        return trimmed

    def run(self, task):
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": task}]
        for _ in range(self.max_steps):
            messages = self._trim(messages)
            msg = self.llm.chat(messages, TOOLS)

            msg = self.llm.chat(messages, TOOLS)
            if not msg.tool_calls:
                messages.append({"role": "assistant", "content": msg.content})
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
        if not any(m["role"] == "system" for m in messages):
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

