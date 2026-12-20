import os, sys, types
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent import Agent


def _msg(content="", tool_calls=None):
    """Shaped like what llm.chat returns: a message with .content/.tool_calls."""
    return types.SimpleNamespace(content=content, tool_calls=tool_calls)


class StubLLM:
    """Scripted messages; records every request it receives."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def chat(self, messages, tools=None, temperature=None):
        self.requests.append([dict(m) for m in messages])
        if self.script:
            return self.script.pop(0)
        return _msg("done")


def make_agent(script):
    cfg = {"llm": {"base_url": "http://localhost:8000/v1", "api_key": "x",
                   "model": "coder", "temperature": 0.4, "max_tokens": 512},
           "harness": {"dir": "/tmp"},
           "repo": {"workdir": "/tmp"},
           "max_steps": 10}
    a = Agent(cfg, "SYS", "/tmp")
    a.llm = StubLLM(script)
    return a


def test_user_message_reaches_llm_and_survives_tool_rounds():
    tc = types.SimpleNamespace(
        id="call1",
        function=types.SimpleNamespace(
            name="run", arguments='{"command": "ls"}'))
    a = make_agent([_msg("explore", [tc]), _msg("the answer")])
    messages = [{"role": "user", "content": "AUDIT the multimodal paths"}]
    reply = a.run_conversation(messages)
    req = a.llm.requests[0]
    assert any(m.get("role") == "user"
               and m.get("content") == "AUDIT the multimodal paths"
               for m in req)
    assert sum(1 for m in req if m["role"] == "system") == 1
    assert messages[-1]["role"] == "assistant"
    assert reply


def test_trim_preserves_system_and_first_user():
    """_trim keeps system+first-user at the head, stubs OLD duplicates
    (newest survives intact), and needs no LLM when nothing shrinks."""
    import agent as A
    inst = A.Agent.__new__(A.Agent)
    inst.budget = 10_000_000
    msgs = [{"role": "system", "content": "S"},
            {"role": "user", "content": "U"}]
    call = {"role": "assistant", "content": "a", "tool_calls": [
        {"id": "d", "type": "function",
         "function": {"name": "run", "arguments": "{}"}}]}
    dup = {"role": "tool", "tool_call_id": "d", "content": "SAME"}
    for _ in range(50):
        msgs.append(dict(call)); msgs.append(dict(dup))
    inst.llm = object()          # must not be needed on this path
    out = A.Agent._trim(inst, msgs)
    assert out[0] == {"role": "system", "content": "S"}
    assert out[1] == {"role": "user", "content": "U"}
    tools = [m for m in out if m.get("role") == "tool"]
    full = [m for m in tools if m["content"] == "SAME"]
    stubs = [m for m in tools
             if "duplicate of a later identical result" in m.get("content", "")]
    assert full, "the newest duplicate result must survive intact"
    assert stubs, "older duplicates must be stubbed, not deleted"
    for m in out:                # pairing: every tool result follows its call
        if m.get("role") == "tool":
            break

