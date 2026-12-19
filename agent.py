import json, sys
from llm import LLM
from tools import TOOLS, execute, CONTEXT

NL = chr(10)


class Agent:
    def __init__(self, cfg, system_prompt, workdir):
        self.llm = LLM(cfg["llm"])
        self.max_steps = cfg.get("max_steps", 40)
        self.system = system_prompt
        CONTEXT["workdir"] = workdir
        CONTEXT["harness_dir"] = cfg["harness"]["dir"]
        CONTEXT["py"] = sys.executable

    def _tokens(self, messages):
        total = 0
        for m in messages:
            total += len(str(m.get("content") or ""))
        return total // 4

    def _trim(self, messages):
        budget = 50000
        if self._tokens(messages) <= budget:
            return messages
        head = messages[:2]
        tail = messages[2:]
        while tail and self._tokens(head + tail) > budget:
            tail = tail[1:]
            while tail and tail[0]["role"] == "tool":
                tail = tail[1:]
        print("  [context trimmed to %d messages]" % len(head + tail))
        return head + tail

    def _append_assistant(self, messages, msg):
        entry = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name,
                              "arguments": tc.function.arguments}}
                for tc in msg.tool_calls]
        messages.append(entry)

    def _loop(self, messages):
        last_calls = []
        for _ in range(self.max_steps):
            msg = self.llm.chat(messages, TOOLS)
            if not msg.tool_calls:
                self._append_assistant(messages, msg)
                return msg.content
            sigs = [(tc.function.name, tc.function.arguments)
                    for tc in msg.tool_calls]
            # loop guard: identical call 3 times in a row gets a nudge
            if (sigs and len(last_calls) >= 2
                    and sigs == last_calls[-1] == last_calls[-2]):
                self._append_assistant(messages, msg)
                for tc in msg.tool_calls:
                    messages.append({
                        "role": "tool", "tool_call_id": tc.id,
                        "content": ("You already ran this exact call twice"
                                    " with the same result. Do something"
                                    " DIFFERENT: change strategy, read"
                                    " another file, or answer the question.")})
                last_calls.append(sigs)
                continue
            self._append_assistant(messages, msg)
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                print("  -> %s(%s)" % (tc.function.name, str(args)[:120]))
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": execute(tc.function.name, args)})
            last_calls.append(sigs)
            messages[:] = self._trim(messages)
        return None

    def run(self, task):
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": task},
        ]
        answer = self._loop(messages)
        if answer is None:
            return "(max steps reached)"
        reminder = ("(reminder) The original task was:" + NL + task[:1000]
                   + NL + "Answer it completely, using the evidence above.")
        final = self.llm.chat(messages + [{"role": "user", "content": reminder}])
        content = final.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": content})
        return content

    def run_conversation(self, messages):
        if not any(m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": self.system})
        last_q = ""
        for m in reversed(messages):
            if m["role"] == "user":
                last_q = m["content"]
                break
        answer = self._loop(messages)
        if answer and last_q:
            reminder = ("(reminder) The user's question was:" + NL
                       + last_q[:500] + NL
                       + "Answer THAT question directly and completely,"
                         " using the evidence above. Never substitute a"
                         " survey for an answer.")
            final = self.llm.chat(messages + [{"role": "user",
                                               "content": reminder}])
            content = final.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": content})
            return content
        return answer or "(no reply)"
