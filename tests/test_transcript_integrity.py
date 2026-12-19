import os, sys, types
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent import Agent


class StubLLM:
    """Scripted responses; records every request it receives."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def chat(self, messages, tools=None):
        self.requests.append([dict(m) for m in messages])
        if self.script:
            return self.script.pop(0)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content="done",
                                              tool_calls=None))])


def make_agent(script):
    cfg = {"llm": {"base_url": "http://localhost:8000/v1", "api_key": "x", "model": "coder", "temperature": 0.4, "max_tokens": 512},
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
    first = types.SimpleNamespace(content="explore", tool_calls=[tc])
    second = types.SimpleNamespace(content="the answer", tool_calls=None)
    a = make_agent([first, second])
    messages = [{"role": "user", "content": "AUDIT the multimodal paths"}]
    reply = a.run_conversation(messages)
    req = a.llm.requests[0]
    # the user's message must be in the FIRST request, verbatim
    assert any(m.get("role") == "user"
               and m.get("content") == "AUDIT the multimodal paths"
               for m in req)
    # exactly one system prompt
    assert sum(1 for m in req if m["role"] == "system") == 1
    # history ends with an assistant message and we returned text
    assert messages[-1]["role"] == "assistant"
    assert reply


def test_trim_preserves_system_and_first_user():
    a = make_agent([])
    msgs = [{"role": "system", "content": "S"},
            {"role": "user", "content": "U" * 100}]
    for i in range(60):
        msgs.append({"role": "assistant", "content": "", "tool_calls": []})
        msgs.append({"role": "tool", "tool_call_id": str(i),
                     "content": "x" * 4000})
    trimmed = a._trim(msgs)
    assert trimmed != msgs                      # trimming happened
    assert trimmed[0]["role"] == "system"     # system kept
    assert trimmed[1]["role"] == "user"        # first user message kept
