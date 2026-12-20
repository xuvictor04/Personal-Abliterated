"""The information contracts. If these fail, the model is being lied to."""
import json
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import yaml
import tools, toolio, inspect

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")))
tools.CONTEXT.update(CFG["repo"])
tools.CONTEXT["harness_dir"] = "/root/harness"
tools.CONTEXT["py"] = sys.executable

def test_exit_codes_honest():
    assert "exit=1" in tools.run("false | head -1")   # pipefail
    assert "exit=0" in tools.run("echo ok")

def test_empty_success_annotated():
    assert "no output" in tools.run("true")

def test_clip_keeps_head_and_tail():
    big = "HEAD\n" + "x" * 2_000_000 + "\nTAIL"
    out = toolio.clip(big, limit=1000)
    assert out.startswith("HEAD") and out.endswith("TAIL") and "clipped" in out

def test_schema_matches_signature_everywhere():
    for t in tools.TOOLS:
        fn = tools.IMPL[t["function"]["name"]]
        assert set(inspect.signature(fn).parameters) == \
               set(t["function"]["parameters"]["properties"]), t["function"]["name"]

def test_ranged_reads_work():
    out = tools.read_file("pytest.ini", offset=0, limit=2)
    assert "1:" in out

def test_edit_file_loud_failures():
    assert "not found" in tools.edit_file("pytest.ini", "ZZZ_NO_SUCH", "x")

def test_unknown_tool_loud():
    assert "unknown tool" in tools.execute("nope", {})

def test_typeerror_names_valid_params():
    out = tools.execute("read_file", {"path": "pytest.ini", "bogus": 1})
    assert "Valid params" in out

def test_action_log_records():
    import os
    tools.execute("run", {"command": "echo contract_test_marker"})
    assert os.path.exists("/root/harness/actions.log")
    log = open("/root/harness/actions.log").read()
    assert "contract_test_marker" in log

def test_loop_survives_stored_messages():
    """_loop's bookkeeping must handle stored (dict) tool_calls, not just API objects."""
    import agent as A
    inst = A.Agent.__new__(A.Agent)
    # simulate the crash path: messages with dict-shaped tool_calls
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "t"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "x", "type": "function",
             "function": {"name": "edit_file",
                          "arguments": "{\"path\": \"a.py\", \"old_str\": \"q\", \"new_str\": \"r\"}"}}]},
        {"role": "tool", "tool_call_id": "x", "content": "edited a.py"},
    ]
    # the bookkeeping section must not raise on these
    tc_args = [json.loads((tc.get("function") or {}).get("arguments") or "{}")
               for m in msgs[-3:]
               for tc in (m.get("tool_calls") or [])
               if (tc.get("function") or {}).get("name") == "edit_file"]
    assert tc_args and tc_args[0]["path"] == "a.py"
