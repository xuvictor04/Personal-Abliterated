# self.modality = modality_idx
# to:
# self.modality = self.modality_names[modality_idx]
```

## durable policy (act on these only when the task calls for it)
- [policy 2026] Tool results are delivered and preserved UNMODIFIED - no stubs,
  no eliding, no cropping of results by the harness. Context is bounded by
  compaction only. Any future mechanism must observe, never rewrite, the
  model's history.
- [policy 2026] Notes in this file are FACTS and CONTEXT, not standing orders.
  Never start fixing something just because a note here describes a bug;
  act only when the current task asks for it.
- [context 2026] Known open bug in the target repo (fix only when asked):
  scale/multimodal/model.py RoPE/attention. The `if cos.dim() == 3:
  cos = cos[0,0,:hd//4]` hack in scale/model.py Attention.heads drops all
  positional info AND breaks the base text model; the base Transformer's
  rope_cos[:T, None] shape (T,1,hd/2) was already correct. Tests:
  tests/multimodal/test_multimodal_model.py.
- [env 2026] If ModuleNotFoundError importing agent/llm, install deps for THAT
  interpreter before assuming code is broken.
- [ops 2026] Never paste composite shell scripts into interactive terminals;
  write to a file and run the file.

## durable policy (act on these only when the task calls for it)
- [policy 2026] Tool results are delivered and preserved UNMODIFIED - no stubs,
  no eliding, no cropping of results by the harness. Context is bounded by
  compaction only. Any future mechanism must observe, never rewrite, the
  model's history.
- [policy 2026] Notes in this file are FACTS and CONTEXT, not standing orders.
  Never start fixing something just because a note here describes a bug;
  act only when the current task asks for it.
- [context 2026] Known open bug in the target repo (fix only when asked):
  scale/multimodal/model.py RoPE/attention. The `if cos.dim() == 3:
  cos = cos[0,0,:hd//4]` hack in scale/model.py Attention.heads drops all
  positional info AND breaks the base text model; the base Transformer's
  rope_cos[:T, None] shape (T,1,hd/2) was already correct. Tests:
  tests/multimodal/test_multimodal_model.py.
- [env 2026] If ModuleNotFoundError importing agent/llm, install deps for THAT
  interpreter before assuming code is broken.
- [ops 2026] Never paste composite shell scripts into interactive terminals;
  write to a file and run the file.

