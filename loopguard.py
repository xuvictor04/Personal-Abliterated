"""Anti-loop guards v2. Call guard(messages) before every LLM request.
Repetition detection keys on (tool name, full arguments) - ANY tool."""
import json
from loopdefs import (
    REPEMPT_THRESHOLD, CHECKPOINT_EVERY, get_loop_detection_key, is_repetition
)

CONTRACT = """Two kinds of memory exist: (1) the repository (Status.md,
decision docs, code) describes the PROJECT; (2) this conversation's own
history and memory.md describe what WE recently did together. For questions
about recent work, summarize from the conversation above or read memory.md -
do not search the repo for them. For questions about the project, search the
repo. You prefer understanding over re-running. When a command fails,
it's usually telling you exactly which two parts of the code disagree - reading
the relevant lines of source is faster than re-executing. A good habit:
before each tool call, one line: PLAN: <what this action changes or reveals>.
Note that the shell will decline to run a command identical to a previous
failed one - so vary the command, or inspect/edit files instead."""

NUDGE_TEMPLATE = (
    "NOTICE: you have made the identical tool call {n} times "
    "({call}). Repeating it will return the same result. Instead: state "
    "what you learned from it and what DIFFERENT action comes next."
)

def _call_key_repr(key):
    if isinstance(key, str):              # loopdefs.get_loop_detection_key format
        return key[:80]
    name, args = key                     # legacy tuple format
    return (name or "?") + "(" + (args or "")[:80] + ")"

def _last_k_calls(msgs, k=3):
    calls = []
    for m in reversed(msgs):
        for tc in reversed(m.get("tool_calls") or []):
            calls.append(get_loop_detection_key(tc))
            if len(calls) >= k:
                return calls
    return calls

def _last_tool_result(msgs):
    for m in reversed(msgs):
        if m.get("role") == "tool" and isinstance(m.get("content"), str):
            return m["content"].strip().replace("\n", " | ")[-200:]
    return ""

def guard(messages):
    interventions = []
    if messages and messages[0].get("role") == "system" \
            and "Two kinds of memory" not in messages[0].get("content", ""):
        messages[0]["content"] = (messages[0].get("content") or "") + "\n" + CONTRACT
        interventions.append("contract-merged")
    
    # Use principled repetition detection
    calls = _last_k_calls(messages, k=REPEMPT_THRESHOLD)
    if is_repetition(calls, k=REPEMPT_THRESHOLD):
        messages.append({"role": "user", "content": NUDGE_TEMPLATE.format(
            n=REPEMPT_THRESHOLD, call=_call_key_repr(calls[0]))})
        interventions.append("repetition-nudge")
    
    # Use principled checkpoint insertion
    if not interventions and messages \
            and len(messages) % CHECKPOINT_EVERY == 0:
        messages.append({"role": "user", "content":
            "CHECKPOINT: 3 lines - (a) goal, (b) verified working, "
            "(c) current blocker. Then continue."})
        interventions.append("checkpoint")
    return messages, interventions
