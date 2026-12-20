"""Tests for loop defense BEHAVIOR implementations."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from loopdefs import (
    is_loop_stubable, is_empty_success, is_empty_failure, should_compact,
    is_duplicate_result, is_repetition, get_loop_detection_key, MAX_MESSAGES,
    COMPACT_MIN_TOKENS, COMPACT_MILESTINES_MIN, MAX_MILESTINES
)


def test_is_loop_stubable():
    """Results that are too long or contain dynamic content shouldn't be stubbed."""
    # Short static result should be stubbable
    assert is_loop_stubable("result seen 1x now")
    
    # Long result shouldn't be stubbable
    assert not is_loop_stubable("x" * 3000)
    
    # Result with timestamp shouldn't be stubbable
    assert not is_loop_stubable("result with 1234567890 timestamp")
    
    # Result with PID shouldn't be stubbable
    assert not is_loop_stubable("result with pid=12345")


def test_is_empty_success():
    """Determine if a command succeeded but produced no output."""
    # Empty success
    assert is_empty_success("exit=0\n\n")
    
    # Success with output
    assert not is_empty_success("exit=0\nsome output\n")
    
    # Failure
    assert not is_empty_success("exit=1\n")


def test_is_empty_failure():
    """Determine if a search command failed with no output (NOT FOUND)."""
    # Search failure with no output
    assert is_empty_failure("exit=1\n\n\n")
    
    # Search success with no output - NOT a failure
    assert not is_empty_failure("exit=0\n\n\n")
    
    # Search with output
    assert not is_empty_failure("exit=0\nmatch found\n")
    
    # Non-search failure
    assert not is_empty_failure("exit=1\nerror message\n")


def test_should_compact():
    """Determine if context should be compacted."""
    # Not enough messages (below MAX_MESSAGES=400)
    messages = [{"role": "user", "content": "x"}] * 10
    assert not should_compact(messages)
    
    # Enough messages but not enough milestones (still below MAX_MESSAGES)
    messages = [{"role": "user", "content": "x"}] * 50
    messages.extend([{"role": "assistant", "content": "y"}] * 2)
    assert not should_compact(messages)
    
    # Enough messages (at or above MAX_MESSAGES) and milestones
    messages = [{"role": "user", "content": "x"}] * 400
    messages.extend([{"role": "assistant", "content": "y"}] * 5)
    assert should_compact(messages)


def test_is_duplicate_result():
    """Determine if two tool results represent the same state."""
    # Same results
    assert is_duplicate_result("result", "result")
    
    # Same results with exit codes
    assert is_duplicate_result("exit=0\nresult", "exit=0\nresult")
    
    # Different results
    assert not is_duplicate_result("result1", "result2")
    
    # Different results with different exit codes
    assert not is_duplicate_result("exit=0\nresult", "exit=1\nresult")


def test_is_repetition():
    """Determine if the last k calls are identical."""
    calls = ["tool1:arg1", "tool1:arg1", "tool1:arg1"]
    assert is_repetition(calls, k=3)
    
    # Not enough calls
    calls = ["tool1:arg1", "tool1:arg1"]
    assert not is_repetition(calls, k=3)
    
    # Different calls
    calls = ["tool1:arg1", "tool1:arg1", "tool2:arg2"]
    assert not is_repetition(calls, k=3)


def test_get_loop_detection_key():
    """Generate a key for loop detection from a tool call."""
    # Dict-style tool call
    tc = {"function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}
    key = get_loop_detection_key(tc)
    assert key.startswith("read_file:")
    
    # API-style tool call
    class FakeToolCall:
        def __init__(self):
            self.function = type('obj', (object,), {
                'name': 'edit_file',
                'arguments': '{"path": "b.py"}'
            })()
    tc = FakeToolCall()
    key = get_loop_detection_key(tc)
    assert key.startswith("edit_file:")


def test_constants():
    """Test that constants have reasonable values."""
    assert MAX_MESSAGES == 400
    assert COMPACT_MIN_TOKENS == 30000
    assert COMPACT_MILESTINES_MIN == 3
    assert MAX_MILESTINES == 40

def test_guard_nudge_survives_string_keys():
    """Crash regression: guard() nudges on 3 identical calls whether the
    call keys are tuples or loopdefs string keys."""
    import loopguard as G
    for key in ("run({\"command\": \"ls\"}", ("run", '{"command": "ls"}')):
        msgs = [{"role": "system", "content": "s"}]
        for _ in range(3):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": "k", "type": "function",
                 "function": {"name": "run", "arguments": '{"command": "ls"}'}}]})
            msgs.append({"role": "tool", "tool_call_id": "k", "content": "r"})
        out, iv = G.guard(msgs)
        assert "repetition-nudge" in iv, f"nudge must fire for key {type(key)}"
