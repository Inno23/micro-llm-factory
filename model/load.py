"""Load a trained checkpoint and its tokenizer."""
from __future__ import annotations

import torch

from configs.schema import cache_dir, run_dir
from model.transformer import ModelConfig, Transformer
from tokenizer.bpe import load_tokenizer


class Generator:
    def __init__(self, cfg: dict, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = run_dir(cfg) / "best.pt"
        if not path.exists():
            raise SystemExit(f"{path} not found. Train this niche first.")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.cfg, self.step = ck["config"], ck["step"]
        self.model = Transformer(ModelConfig.from_config(self.cfg))
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.tok = load_tokenizer(cache_dir(cfg) / "tokenizer.json")

    def __call__(self, prompt: str, temperature: float = 0.0, max_new_tokens: int = 480) -> str:
        return self.many([prompt], temperature, max_new_tokens)[0]

    def many(self, prompts: list[str], temperature: float = 0.0, max_new_tokens: int = 480,
             batch_size: int = 32) -> list[str]:
        """Generate for many prompts, batching those with equal token length. Keeps input order."""
        bos, eos = self.tok.token_to_id("<bos>"), self.tok.token_to_id("<eos>")
        ids = [[bos] + e.ids for e in self.tok.encode_batch(prompts, add_special_tokens=False)]
        if max(map(len, ids)) >= self.cfg["model_params"]["seq_len"]:
            raise ValueError("prompt is longer than seq_len")
        groups: dict[int, list[int]] = {}
        for i, x in enumerate(ids):
            groups.setdefault(len(x), []).append(i)
        out = [""] * len(ids)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            for members in groups.values():
                for k in range(0, len(members), batch_size):
                    part = members[k:k + batch_size]
                    new = self.model.generate([ids[i] for i in part], max_new_tokens, eos, temperature)
                    for i, n in zip(part, new):
                        out[i] = self.tok.decode(n, skip_special_tokens=False)
        return out
