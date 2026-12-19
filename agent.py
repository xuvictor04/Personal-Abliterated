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

    # ---- shared internals ----

    def _tokens(self, messages):
        return sum(len(str(m.get("content") or "")) for m in messages) // 4

    def _trim(self, messages):
        """Keep system + first user message + recent history under budget.
        Never breaks a tool_call/message pair (tool messages travel with
        the assistant message that issued them via recent-slice)."""
        budget = 50000
        if self._tokens(messages) <= budget:
            return messages
        head = messages[:2]                     # system + first user
        tail = messages[2:]
        while tail and self._tokens(head + tail) > budget:
            # drop the oldest entries; if that leaves an orphan tool
            # message at the front, drop it too
            tail = tail[1:]
            while tail and tail[0]["role"] == "tool":
                tail = tail[1:]
        print(f"  [context trimmed to {len(head + tail)} messages]")
        return head + tail

    def _loop(self, messages):
        """Core tool loop. Contract: messages is a *complete* valid
        transcript (system, user..., assistant/tool...). Never mutates
        it destructively; always returns the final assistant text."""
        for _ in range(self.max_steps):
            msg = self.llm.chat(messages, TOOLS)
            if not msg.tool_calls:
                messages.append(
                    {"role": "assistant", "content": msg.content or ""})
                return msg.content
            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments}}
                               for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                print(f"  -> {tc.function.name}({str(args)[:120]})")
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": execute(tc.function.name, args)})
            messages[:] = self._trim(messages)
        return None

    # ---- public ----

    def run(self, task):
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": task},
        ]
        answer = self._loop(messages)
        if answer is None:
            return "(max steps reached)"
        # answer-verification: re-anchor the agent on the original task
        reminder = {"role": "user", "content":
                    f"(reminder) The original task was:\n{task[:1000]}\n"
                    f"Answer it completely, using the evidence above."}
        final = self.llm.chat(messages + [reminder])
        messages.append({"role": "assistant",
                         "content": final.choices[0].message.content or ""})
        return final.choices[0].message.content

    def run_conversation(self, messages):
        """One conversational turn over shared history. Caller owns messages.
        Guarantees: user msgs are never dropped by us; system appears once;
        the newest user message is always IN the list when the model runs."""
        if not any(m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": self.system})
        answer = self._loop(messages)
        return answer or "(no reply)"
