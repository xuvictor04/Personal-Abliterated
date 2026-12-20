"""Loop defense constants and principled behaviors.

BEHAVIOR (pinned by tests):
  - The model always keeps its FRESHEST tool result (stubbing newest-first).
  - Context can always shrink below thresholds (no infinite loops).
  - Empty failed searches state their meaning (NOT FOUND vs. no matches).
  - Loops break determinism once (repetition detection).
"""
import re

# ============ BEHAVIOR CONSTANTS ============

# Context management thresholds
MAX_MESSAGES = 400
COMPACT_MIN_TOKENS = 30000  # Only compact if we have enough tokens to shrink
COMPACT_MILESTINES_MIN = 3  # Need at least this many milestones to compact
MAX_MILESTINES = 40  # Cap milestones to prevent context explosion

# Loop detection thresholds
REPEMPT_THRESHOLD = 3  # How many identical calls before nudge
CHECKPOINT_EVERY = 40  # Insert checkpoint every N messages

# Tool result handling
MAX_TOOL_OUTPUT = 900_000
MAX_TOOL_OUTPUT_HALF = MAX_TOOL_OUTPUT // 2

# File edit bookkeeping
UNVERIFIED_FIX_THRESHOLD = 3  # How many edits without execution before warning

# ============ BEHAVIOR IMPLEMENTATIONS ============

def is_loop_stubable(result: str) -> bool:
    """Determine if a tool result can be stubbed (replaced with reference)."""
    # Results that are too long or contain dynamic content shouldn't be stubbed
    if len(result) > 2000:
        return False
    # Results with timestamps, PIDs, or dynamic content shouldn't be stubbed
    if re.search(r'\d{10,}', result) or re.search(r'pid=\d+', result):
        return False
    return True


def is_empty_success(result: str) -> bool:
    """Determine if a command succeeded but produced no output."""
    # Check for exit=0 with no stdout/stderr
    if "exit=0" in result and not result.strip().replace("exit=0", "").strip():
        return True
    return False


def is_empty_failure(result: str) -> bool:
    """Determine if a command failed with no output (likely NOT FOUND)."""
    # Check for non-zero exit with no stdout/stderr
    if "exit=1" in result:
        # Extract stdout and stderr parts
        lines = result.strip().splitlines()
        # Remove the exit=1 line
        output_lines = [l for l in lines if not l.startswith("exit=")]
        if not output_lines or not ''.join(output_lines).strip():
            return True
    return False


def should_compact(messages: list) -> bool:
    """Determine if context should be compacted."""
    if len(messages) < MAX_MESSAGES:
        return False
    
    # Count milestones
    milestones = [m for m in messages if m.get("role") == "assistant" and m.get("content")]
    if len(milestones) < COMPACT_MILESTINES_MIN:
        return False
    
    return True


def is_duplicate_result(result1: str, result2: str) -> bool:
    """Determine if two tool results represent the same state."""
    # Exit codes MUST participate in comparison - success and failure are different states
    return result1.strip() == result2.strip()


def is_repetition(calls: list, k: int = REPEMPT_THRESHOLD) -> bool:
    """Determine if the last k calls are identical."""
    if len(calls) < k:
        return False
    return len(set(calls[-k:])) == 1


def get_loop_detection_key(tool_call) -> str:
    """Generate a key for loop detection from a tool call."""
    fn = tool_call.get("function", {}) if isinstance(tool_call, dict) else tool_call.function
    name = fn.get("name", "") if hasattr(fn, 'get') else fn.name
    args = fn.get("arguments", "") if hasattr(fn, 'get') else fn.arguments
    return f"{name}:{args[:100]}"
