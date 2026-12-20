"""Action log: every tool call + result hash, append-only.
The model reads this via harness_read('actions.log') to observe its own
behavior - the self-correction loop is the model's, not the harness's."""
import time

def log_action(name, args, result):
    import hashlib
    rh = hashlib.sha256(result.encode()).hexdigest()[:8]
    with open("/root/harness/actions.log", "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {name}({str(args)[:80]}) -> {rh}\n")
