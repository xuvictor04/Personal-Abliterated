"""Agent: the tool loop, designed once.

Layers, each in ONE place:
  1. STREAM   - append/transcript: every message is recorded live
  2. LOOP     - one honest dispatch: guard -> llm -> tools -> record
  3. STATE    - the model's own analysis is captured and bound on loops
  4. MEMORY   - boundary-aware compaction with milestones
Contracts (tests/test_contracts.py): results honest, loops marked,
own-words binding fires on any loop, transcript complete.
"""
import json, sys, time, hashlib, re
from llm import LLM
from tools import TOOLS, execute, CONTEXT
from loopguard import guard

NL = chr(10)
DEFAULT_TOKEN_BUDGET = 900000
TRANSCRIPT = "/root/harness/live.jsonl"


# ---------- layer 1: the stream ----------

def record(m):
    """Every message enters the transcript the moment it exists."""
    try:
        with open(TRANSCRIPT, "a") as f:
            f.write(json.dumps({"ts": time.strftime("%H:%M:%S"), **m}) + "\n")
    except Exception:
        pass


class Agent:
    def __init__(self, cfg, system_prompt, workdir):
        self.llm = LLM(cfg["llm"])
        self.max_steps = cfg.get("max_steps", 40)
        self.system = system_prompt
        self.budget = DEFAULT_TOKEN_BUDGET
        self.pending = []          # mid-turn interrupts (chat.py fills)
        self.working = False
        CONTEXT["workdir"] = workdir
        CONTEXT["harness_dir"] = cfg["harness"]["dir"]
        CONTEXT["py"] = sys.executable

    # ---------- layer 4: memory ----------

    def _tokens(self, messages):
        total = 0
        for m in messages:
            total += len(str(m.get("content") or ""))
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                total += len(str(fn.get("arguments") or "")) + 20
            total += 10
        return total // 3

    def _trim(self, messages):
        # collapse duplicates NEWEST-FIRST: the freshest result survives;
        # older copies become stubs so tool_call -> result pairing holds
        import hashlib
        seen, stubbed = set(), 0
        n = len(messages)
        for i in range(n - 1, -1, -1):
            m = messages[i]
            if m.get("role") == "tool" and isinstance(m.get("content"), str):
                h = hashlib.sha256(
                    m["content"].split("[result seen")[0].encode()).hexdigest()
                if h in seen and i < n - 4:
                    messages[i] = dict(m, content=(
                        "[duplicate of a later identical result, elided - "
                        "the full text of this result is in context]"))
                    stubbed += 1
                seen.add(h)
        if stubbed:
            print("  [stubbed %d duplicate results]" % stubbed)
        if self._tokens(messages) <= self.budget and len(messages) <= 400:
            return messages
        head, tail_n = messages[:2], 60
        tail_start = len(messages) - tail_n
        while tail_start > len(head) and messages[tail_start].get("role") == "tool":
            tail_start -= 1
        middle = messages[2:tail_start]
        milestones = [m for m in middle
                      if m.get("role") == "assistant" and m.get("content")]
        try:
            summary = self.llm.chat([
                {"role": "system", "content":
                 "Summarize: goals, files touched, bugs fixed, tests, "
                 "current hypothesis. 15 lines max."},
                {"role": "user", "content": self._as_text(middle)}], tools=None)
            s = summary.content if hasattr(summary, "content") else str(summary)
            with open("/root/harness/memory.md", "a") as f:
                f.write("\n\n## session compaction\n" + s)
            compacted = head + milestones + messages[tail_start:] + [
                {"role": "user", "content": "(history compacted into memory.md)"}]
        except Exception:
            compacted = head + milestones + messages[tail_start:]
        print("  [compacted %d -> %d, %d milestones]"
              % (len(messages), len(compacted), len(milestones)))
        return compacted

    def _as_text(self, messages):
        out = []
        for m in messages:
            role = m.get("role", "?")
            if m.get("tool_calls"):
                cmds = "; ".join(tc["function"]["arguments"]
                                for tc in m["tool_calls"])
                out.append(role + " ran " + cmds)
            elif isinstance(m.get("content"), str):
                out.append(role + ": " + m["content"][:500])
        return "\n".join(out)

    # ---------- layer 3: state ----------

    def _own_analysis(self, messages):
        """The model's most recent text - loops bind the model to its words."""
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("content"):
                return m["content"].strip()
        return None

    def _bind_own_words(self, result, own):
        """General: on a loop, extract the file the model's own analysis
        names, and state the un-acted-upon fix as the pending task."""
        if "This is a loop" not in result or not own:
            return result
        # find files its analysis mentions - general, no project knowledge
        files = re.findall(r"[\w/]+\.py", own)
        file_note = ""
        if files:
            uniq = sorted(set(files))
            file_note = (" The files your own analysis names: "
                         + ", ".join(uniq)
                         + ". An edit to one of these is the action your "
                           "analysis implies.")
        if any(w in own.lower() for w in ("fix", "edit", "change", "should be")):
            tail = ("You stated this fix but have not made the edit it "
                    "describes." + file_note)
        else:
            tail = ("Your planned action produced no new information. "
                    "Choose a DIFFERENT action: another read returns the "
                    "same thing - vary the query, edit a file, or answer.")
        return result.replace(
            "This is a loop: repeating it returns nothing new.",
            "This is a loop: repeating it returns nothing new.\n"
            "YOUR OWN analysis, stated moments ago:\n\"" + own[:400]
            + "\"\n" + tail)

    # ---------- layer 2: the loop ----------

    def _append(self, messages, entry):
        messages.append(entry)
        record(entry)

    def _deliver_interrupts(self, messages):
        for line in list(self.pending):
            self._append(messages, {"role": "user",
                                    "content": "[user interrupt] " + line})
        self.pending.clear()

    def _loop(self, messages):
        _edited_files = {}   # path -> True until something executes it
        for _ in range(self.max_steps):
            # self-verification fact: edits that nothing has run since
            for tc_args in [json.loads((tc.get("function") or {}).get("arguments") or "{}")
                            for m in messages[-3:]
                            for tc in (m.get("tool_calls") or [])
                            if (tc.get("function") or {}).get("name") == "edit_file"]:
                _edited_files[tc_args.get("path", "?")] = True
            for m in messages[-3:]:
                if m.get("role") == "tool":
                    c = m.get("content") or ""
                    for p in list(_edited_files):
                        if ("exit=0" in c or "exit=1" in c) and p.split("/")[-1].replace(".py", "") in c:
                            _edited_files.pop(p)   # something ran code touching it
            if _edited_files and messages and messages[-1].get("role") == "tool":
                p = list(_edited_files)[-1]
                messages.append({"role": "user", "content":
                    "[unverified fix] " + p + " was edited but nothing has "
                    "executed it since. An edit is not a fix until something "
                    "runs it. Verify with a test before further edits."})
                record(messages[-1])
                _edited_files.clear()
            messages, _iv = guard(messages)
            self._deliver_interrupts(messages)

            import json as _j
            _keys = []
            for m in reversed(messages[-8:]):
                for tc in (m.get("tool_calls") or []):
                    fn = tc.get("function") or {}
                    _keys.append((fn.get("name"),
                                  fn.get("arguments") or ""))
            temp = 0.9 if (len(_keys) >= 3 and len(set(_keys[:3])) == 1) else None
            msg = self.llm.chat(messages, TOOLS, temperature=temp)
            if not msg.tool_calls:
                entry = {"role": "assistant", "content": msg.content or ""}
                self._append(messages, entry)
                return msg.content

            own = self._own_analysis(messages)

            entry = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name,
                                  "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls]
            self._append(messages, entry)

            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                print("  -> %s(%s)" % (tc.function.name, str(args)[:120]))
                result = execute(tc.function.name, args)
                result = self._bind_own_words(result, own)
                self._append(messages, {"role": "tool",
                                        "tool_call_id": tc.id,
                                        "content": result})

            messages[:] = self._trim(messages)
        return None

    # ---------- entry points ----------

    def run(self, task):
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": task},
        ]
        record(messages[0]); record(messages[1])
        answer = self._loop(messages)
        if answer is None:
            return "(max steps reached)"
        reminder = ("(reminder) The original task was:" + NL + task[:1000]
                    + NL + "Answer it completely, using the evidence above.")
        final = self.llm.chat(messages + [{"role": "user", "content": reminder}])
        content = final.content or ""
        self._append(messages, {"role": "assistant", "content": content})
        return content

    def run_conversation(self, messages):
        if not any(m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": self.system})
            record(messages[0])
        last_q = ""
        for m in reversed(messages):
            if m["role"] == "user":
                last_q = m["content"]
                break
        answer = self._loop(messages)
        if answer and last_q:
            reminder = ("(reminder) The user's question was:" + NL + last_q[:500]
                        + NL + "Answer THAT question directly and completely,"
                          " using the evidence above.")
            final = self.llm.chat(messages + [{"role": "user", "content": reminder}])
            content = final.content or ""
            self._append(messages, {"role": "assistant", "content": content})
            return content
        return answer or "(no reply)"
