"""Local open-weight LLM for writing work orders (no API key, runs offline after the first download).

Default model: Qwen2.5-1.5B-Instruct (Apache-2.0, ~3 GB). Greedy decoding, so the same input
always gives the same text (reproducible demo and evaluation).
"""
from __future__ import annotations

import time

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class LocalLLM:
    def __init__(self, model_name: str = DEFAULT_MODEL, max_new_tokens: int = 400, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        self.model_name, self.device, self.max_new_tokens = model_name, device, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.last_stats: dict = {}

    def chat(self, system: str, user: str, examples: list[tuple[str, str]] = ()) -> str:
        """examples: (user, assistant) pairs shown before the real request (few-shot prompting)."""
        import torch
        msgs = [{"role": "system", "content": system}]
        for u, a in examples:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": user})
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.device)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.eos_token_id)
        new = out[0, ids.shape[1]:]
        dt = time.time() - t0
        self.last_stats = {"prompt_tokens": int(ids.shape[1]), "output_tokens": int(len(new)), "seconds": round(dt, 2),
                           "tokens_per_s": round(len(new) / dt, 1) if dt else None}
        return self.tok.decode(new, skip_special_tokens=True).strip()
