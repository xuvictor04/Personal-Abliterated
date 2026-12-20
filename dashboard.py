#!/usr/bin/env python3
"""Stream dashboard: examine the message history and detect loops.

Usage:
  python3 dashboard.py            # last 40 messages, compact
  python3 dashboard.py 100        # last 100
  python3 dashboard.py 20 60      # messages 20..60
  python3 dashboard.py full       # everything
  python3 dashboard.py tools      # tool calls with results
  python3 dashboard.py loops     # LOOP ANALYSIS: repeated results ranked
  python3 dashboard.py raw        # last message as raw JSON
"""
import json, sys, argparse, hashlib
from collections import Counter

SESSION = "/root/harness/session.json"

def load():
    msgs = json.load(open(SESSION))
    return msgs.get("messages", []) if isinstance(msgs, dict) else msgs

def short(s, n=200):
    s = s or ""
    return s[:n].replace("\n", " | ") + ("…" if len(s) > n else "")

def render(msgs, idx, m, verbose=False):
    role = m.get("role", "?")
    if m.get("tool_calls"):
        for t in m["tool_calls"]:
            fn = t.get("function", {})
            args = (fn.get("arguments") or "")[:160]
            print(f"[{idx:4d}] {role:9s} CALL  {fn.get('name')}({short(args,120)})")
    else:
        c = m.get("content") or ""
        print(f"[{idx:4d}] {role:9s} ({len(c)} ch)  {short(c, 160)}")
        if verbose and len(c) > 160:
            print(" " * 22 + short(c[160:], 400))

def loops_view(msgs):
    """Rank repeated tool results - the loop signature, state-based."""
    seen = {}          # result hash -> (count, first idx, sample)
    for i, m in enumerate(msgs):
        if m.get("role") != "tool" or not isinstance(m.get("content"), str):
            continue
        # find the call this answers (walk back to nearest assistant w/ calls)
        call = "?"
        for j in range(i - 1, -1, -1):
            if msgs[j].get("tool_calls"):
                tc = msgs[j]["tool_calls"][0].get("function", {})
                call = tc.get("name", "?") + "(" + short(tc.get("arguments", ""), 60) + ")"
                break
        h = hashlib.sha256(m["content"].encode()).hexdigest()[:10]
        if h not in seen:
            seen[h] = {"n": 0, "first": i, "call": call, "sample": short(m["content"], 100)}
        seen[h]["n"] += 1
    reps = [(v["n"], v["first"], v["call"], v["sample"]) for v in seen.values() if v["n"] > 1]
    reps.sort(reverse=True)
    total_waste = sum((n - 1) for n, *_ in reps)
    print(f"=== LOOPS: {len(reps)} repeated results, {total_waste} wasted calls ===\n")
    for n, first, call, sample in reps[:20]:
        print(f"  {n}x  [{first:4d}] {call}")
        print(f"        result: {sample}\n")
    if not reps:
        print("  (no repeated results - no loops in this session)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arg", nargs="?", default="40")
    ap.add_argument("second", nargs="?", type=int)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    msgs = load()
    print(f"=== session: {len(msgs)} messages ===\n")

    if a.arg == "raw":
        print(json.dumps(msgs[-1], indent=2)); return
    if a.arg == "loops":
        loops_view(msgs); return
    if a.arg == "tools":
        for i, m in enumerate(msgs):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                render(msgs, i, m)
                if i + 1 < len(msgs) and msgs[i+1].get("role") == "tool":
                    print(" " * 7 + "↳ " + short(msgs[i+1].get("content"), 200))
        return
    if a.arg == "full":
        lo, hi = 0, len(msgs)
    elif a.second is not None:
        lo, hi = int(a.arg), a.second
    else:
        n = int(a.arg); lo, hi = max(0, len(msgs) - n), len(msgs)
    for i in range(lo, min(hi, len(msgs))):
        render(msgs, i, msgs[i], a.verbose)
    print(f"\n=== showing [{lo}..{min(hi,len(msgs))}) of {len(msgs)} ===")

if __name__ == "__main__":
    main()
