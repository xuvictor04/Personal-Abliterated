"""Interactive chat with the agent.

Input is PASTE-SAFE: multi-line pastes are collected into ONE message
(sent ~0.4s after the last line arrives), never fragmented into
separate turns. Type or paste, press Enter, your message sends.
'exit' or Ctrl+C quits.
"""
import select
import sys
import yaml
from agent import Agent, record
from prompts import chat_system

NL = chr(10)
QUIET = 0.4


def read_message():
    """Collect lines until a quiet period. Returns str, or None on EOF."""
    sys.stdout.write(NL + "you> ")
    sys.stdout.flush()
    buf = []
    timeout = None                    # first line: wait as long as needed
    while True:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            break                     # quiet period -> message complete
        line = sys.stdin.readline()
        if not line:                  # EOF (Ctrl+D)
            if buf:
                break
            return None
        buf.append(line.rstrip(NL))
        timeout = QUIET               # subsequent lines: paste window
    return NL.join(buf).strip()


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    print()
    print("=" * 60)
    print("  ✔ HARNESS LIVE — Qwen4-35B-abliterated · 1M ctx · thinking ON")
    print(f"  target repo: {cfg['repo']['workdir']}")
    print("=" * 60)
    print("Paste multi-line messages freely; 'exit' quits.")
    import os
    SESSION = "/root/harness/session.json"
    agent = Agent(cfg, "", cfg["repo"]["workdir"])
    agent.pending_interrupts = []
    agent.system = chat_system()      # after Agent registers context
    messages = []
    if os.path.exists(SESSION) and os.path.getsize(SESSION) > 10:
        import json as _json
        try:
            messages = _json.load(open(SESSION))
            print(f"(resumed session: {len(messages)} messages)")
        except Exception:
            messages = []
    import atexit
    def save_session():
        import json as _json
        _json.dump(messages, open(SESSION, "w"))

    def _save():
        save_session()
        import json as _json
        _json.dump(messages, open(SESSION, "w"))
    atexit.register(_save)
    while True:
        user = read_message()
        if user is None or user == "exit":
            print("bye")
            return
        if not user:
            continue
        messages.append({"role": "user", "content": user})
        record(messages[-1])
        print()
        import _thread, time as _time
        PENDING = []
        def _watch_stdin():
            # collect lines typed while the agent works
            while agent._working:
                try:
                    import select as _s
                    r, _, _ = _s.select([sys.stdin], [], [], 0.5)
                    if r:
                        line = sys.stdin.readline()
                        if line.strip():
                            PENDING.append(line.strip())
                            print(f"  [queued for agent: {line.strip()[:60]}]")
                except Exception:
                    pass
        agent._working = True
        _thread.start_new_thread(_watch_stdin, ())
        try:
            reply = agent.run_conversation(messages)
        finally:
            agent._working = False
        if reply:
            print(reply)
        # continue-pause: a short analysis reply to 'continue' is a pause,
        # not a finish - follow through with one act-on-it prompt
        if user.strip().lower() in ("continue", "go on", "continue what you were doing") \
                and reply and len(str(reply)) < 2000:
            messages.append({"role": "user", "content":
                "[continue] That was your analysis. Now act on it: run the "
                "next tool call that your analysis implies."})
            record(messages[-1])
            reply2 = agent.run_conversation(messages)
            if reply2:
                print(reply2)
        save_session()


if __name__ == "__main__":
    main()
