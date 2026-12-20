#!/usr/bin/env python3
"""Stream dashboard. Complete messages, never cropped.

Modes:
  live              follow the live transcript: full messages as they happen
                    (mid-turn included, Ctrl+C to stop)
  live --compact    same, one-line summaries
  N                 last N saved messages, complete (from session.json)
  A B               messages A..B, complete
  tools             every tool call + full result (saved session)
  loops             repeated results ranked
  raw               last saved message, raw JSON
"""
import json, sys, time, hashlib, argparse
from collections import Counter

SESSION = "/root/harness/session.json"
LIVE = "/root/harness/live.jsonl"

def load_session():
    msgs = json.load(open(SESSION))
    return msgs.get("messages", []) if isinstance(msgs, dict) else msgs

def print_full(idx, m, ts=None):
    role = m.get("role", "?")
    prefix = f"{ts} " if ts else ""
    print("=" * 72)
    print(f"{prefix}[{idx}] role: {role}")
    if m.get("tool_calls"):
        for t in m["tool_calls"]:
            fn = t.get("function", {})
            print(f"  CALL {fn.get('name')}({fn.get('arguments')})")
    if m.get("tool_call_id"):
        print(f"  tool_call_id: {m['tool_call_id']}")
    c = m.get("content")
    if c:
        print("-" * 72)
        print(c)
    print()

def print_compact(idx, m, ts=None):
    role = m.get("role", "?")
    ts = ts or ""
    if m.get("tool_calls"):
        for t in m["tool_calls"]:
            fn = t.get("function", {})
            print(f"{ts} [{idx}] CALL {fn.get('name')}({fn.get('arguments')})")
    else:
        c = m.get("content") or ""
        print(f"{ts} [{idx}] {role}: {c}")

def live_mode(compact=False):
    print(f"=== LIVE: following {LIVE} (Ctrl+C to stop) ===")
    try:      pos = open(LIVE, "r").seek(0, 2), 0
    except FileNotFoundError:
        open(LIVE, "w").close(); pos = (0, 0)
    f = open(LIVE, "r"); f.seek(0, 2)     # end of file
    idx = 0
    try:
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.5); continue
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue          # partial write, next poll gets it
            ts = m.pop("ts", "")
            if compact:
                print_compact(idx, m, ts)
            else:
                print_full(idx, m, ts)
            idx += 1
    except KeyboardInterrupt:
        print("\n(stopped)")

def loops_view(msgs):
    seen = {}
    for i, m in enumerate(msgs):
        if m.get("role") != "tool" or not isinstance(m.get("content"), str):
            continue
        call = "?"
        for j in range(i - 1, -1, -1):
            if msgs[j].get("tool_calls"):
                tc = msgs[j]["tool_calls"][0].get("function", {})
                call = tc.get("name", "?") + "(" + (tc.get("arguments") or "")[:60] + ")"
                break
        h = hashlib.sha256(m["content"].encode()).hexdigest()[:10]
        if h not in seen:
            seen[h] = {"n": 0, "i": i, "call": call, "s": m["content"][:100]}
        seen[h]["n"] += 1
    reps = sorted((v for v in seen.values() if v["n"] > 1),
                 key=lambda v: -v["n"])
    waste = sum(v["n"] - 1 for v in reps)
    print(f"=== LOOPS: {len(reps)} repeated results, {waste} wasted calls ===\n")
    for v in reps[:20]:
        print(f"  {v['n']}x  [{v['i']}] {v['call']}")
        print(f"        {v['s']}\n")
    if not reps:
        print("  (no loops)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="40")
    ap.add_argument("second", nargs="?", type=int)
    ap.add_argument("--compact", action="store_true")
    a = ap.parse_args()

    if a.mode == "live":
        live_mode(a.compact); return

    msgs = load_session()
    print(f"=== session: {len(msgs)} messages ===\n")

    if a.mode == "raw":
        print(json.dumps(msgs[-1], indent=2)); return
    if a.mode == "loops":
        loops_view(msgs); return
    if a.mode == "tools":
        for i, m in enumerate(msgs):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                print_full(i, m)
                if i + 1 < len(msgs) and msgs[i+1].get("role") == "tool":
                    print_full(i + 1, msgs[i + 1])
        return
    if a.mode == "full":
        lo, hi = 0, len(msgs)
    elif a.second is not None:
        lo, hi = int(a.mode), a.second
    else:
        n = int(a.mode); lo, hi = max(0, len(msgs) - n), len(msgs)
    for i in range(lo, min(hi, len(msgs))):
        print_full(i, msgs[i])
    print(f"=== [{lo}..{min(hi,len(msgs))}) of {len(msgs)} ===")

if __name__ == "__main__":
    main()
