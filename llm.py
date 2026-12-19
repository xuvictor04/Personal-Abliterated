import time
from openai import OpenAI

class LLM:
    def __init__(self, cfg):
        self.client = OpenAI(base_url=cfg["base_url"],
                             api_key=cfg.get("api_key", "dummy"), timeout=120)
        self.model = cfg["model"]
        self.temperature = cfg.get("temperature", 0.4)
        self.max_tokens = cfg.get("max_tokens", 8192)

    def chat(self, messages, tools=None):
        for attempt in range(6):
            try:
                import json as _j; open('/root/harness/last_request.json','w').write(_j.dumps({'messages':messages,'tools':tools},indent=1,default=str))
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    tools=tools or None,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens)
                return resp.choices[0].message
            except Exception as e:
                wait = min(2 ** attempt * 2, 60)
                print(f"[llm] retry in {wait}s: {e}")
                time.sleep(wait)
        raise RuntimeError("LLM unreachable after retries")
