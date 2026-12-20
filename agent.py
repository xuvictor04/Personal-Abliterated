import json, sys
from llm import LLM
from tools import TOOLS, execute, CONTEXT

from loopguard import guard

NL = chr(10)


DEFAULT_TOKEN_BUDGET = 900000


_TRANSCRIPT = "/root/harness/live.jsonl"

def _transcript(msg):
    """Live transcript: every message, the moment it enters the stream."""
    import json as _j, time as _t
    try:
        with open(_TRANSCRIPT, "a") as f:
            f.write(_j.dumps({"ts": _t.strftime("%H:%M:%S"),
                             **msg}) + "\n")
    except Exception:
        pass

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
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                total += len(str(fn.get("arguments") or "")) + 20
            total += 10   # per-message overhead (role, framing)
        return total // 3   # conservative: code/JSON ~3 chars/token

    def _trim(self, messages):
        """Boundary-aware compaction: never mutilate exchanges; summarize the middle."""
        _budget = getattr(self, "budget", DEFAULT_TOKEN_BUDGET)
        if self._tokens(messages) <= _budget:
            return messages
        head, tail_n = messages[:2], 60
        tail_start = len(messages) - tail_n
        while tail_start > len(head):
            if messages[tail_start].get("role") == "tool":
                tail_start -= 1
            else:
                break
        middle = messages[2:tail_start]
        milestones = [m for m in middle
                      if m.get("role") == "assistant"
                      and m.get("content") and not m.get("tool_calls")]
        try:
            summary = self.llm.chat([{"role": "system", "content":
                "Summarize this coding-session history. Keep: goals, files touched, "
                "bugs found/fixed (one line each), tests status, current "
                "hypothesis. 15 lines max."},
                {"role": "user", "content": self._as_text(middle)}], tools=None)
            summary_text = summary.content if hasattr(summary, "content") else str(summary)
            with open("/root/harness/memory.md", "a") as f:
                f.write("\n\n## session compaction\n" + summary_text)
            compacted = head + milestones + messages[tail_start:] + [
                {"role": "user", "content":
                 "(history compacted: older exchanges summarized into memory.md; "
                  "milestone messages above are verbatim)"}]
        except Exception:
            compacted = head + milestones + messages[tail_start:]
        print("  [compacted %d -> %d messages, %d milestones kept]"
              % (len(messages), len(compacted), len(milestones)))
        return compacted

    def _as_text(self, messages):
        out = []
        for m in messages:
            role = m.get("role", "?")
            if m.get("tool_calls"):
                cmds = "; ".join(tc["function"]["arguments"] for tc in m["tool_calls"])
                out.append(role + ": ran " + cmds)
            elif isinstance(m.get("content"), str):
                out.append(role + ": " + m["content"][:500])
        return "\n".join(out)

    def _as_text(self, messages):
        out = []
        for m in messages:
            role = m.get("role", "?")
            if m.get("tool_calls"):
                cmds = "; ".join(tc["function"]["arguments"] for tc in m["tool_calls"])
                out.append(role + ": ran " + cmds)
            elif isinstance(m.get("content"), str):
                out.append(role + ": " + m["content"][:500])
        return "\n".join(out)


    def _append_assistant(self, messages, msg):
        entry = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name,
                              "arguments": tc.function.arguments}}
                for tc in msg.tool_calls]
        messages.append(entry)
        _transcript(entry)

    def _loop(self, messages):
        last_calls = []
        for _ in range(self.max_steps):
            messages, _iv = guard(messages)  # loopguard
            # circuit breaker: no new commands in 15 turns = terminate
            _recent = [(tc.get("function", {}).get("name", ""),
                        tc.get("function", {}).get("arguments", ""))
                       for m in messages[-15:] for tc in (m.get("tool_calls") or [])]
            if len(_recent) >= 15 and len(set(_recent)) <= 5:
                print("  [note] many similar commands recently - continuing")
            msg = self.llm.chat(messages, TOOLS)
            if not msg.tool_calls:
                self._append_assistant(messages, msg)
                return msg.content
            sigs = [(tc.function.name, tc.function.arguments)
                    for tc in msg.tool_calls]
            # loop guard: any single call repeated 4+ times this turn
            # human interrupt channel: inject pending lines before next action
            for line in (getattr(self, "pending_interrupts", None) or [])[:]:
                messages.append({"role": "user", "content": "[user interrupt] " + line})
                print("  [interrupt delivered]", flush=True)
            if getattr(self, "pending_interrupts", None):
                self.pending_interrupts[:] = []
            # capture the model's own analysis text (content without calls)
            _own = None
            for _m in reversed(messages[:-1]):
                if _m.get("role") == "assistant" and _m.get("content") \
                        and not _m.get("tool_calls"):
                    _own = _m["content"].strip()
                    break
            self._append_assistant(messages, msg)
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                print("  -> %s(%s)" % (tc.function.name, str(args)[:120]))
                result = execute(tc.function.name, args)
                # if this result is a loop, bind the model to its own words
                if "This is a loop" in result and _own:
                    _quote = _own[:400]
                    result = result.replace(
                        "This is a loop: repeating it returns nothing new.",
                        "This is a loop: repeating it returns nothing new.\n"
                        "YOUR OWN analysis, stated moments ago:\n"
                        "\"" + _quote + "\"\n"
                        "You wrote this plan but have not acted on it. "
                        "Execute your stated plan now, or state a different "
                        "one - do not repeat the call.")
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": result})
                _transcript(messages[-1])
            last_calls.append(sigs)
            messages[:] = self._trim(messages)
        # loopguard: also compact on message count, preserving memory.md
        if len(messages) > 300:
            memory = open("/root/harness/memory.md").read() if \
                __import__("pathlib").Path("/root/harness/memory.md").exists() else ""
            messages[:] = (messages[:2]
                + [{"role": "user", "content": "Compacted history. memory.md:\n" + memory}]
                + messages[-40:])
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
        content = final.content or ""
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
            content = final.content or ""
            messages.append({"role": "assistant", "content": content})
            return content
        return answer or "(no reply)"
