"""Load, override and validate experiment configs."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BASE_TOKENS = ["<pad>", "<bos>", "<eos>"]
REQUIRED = ["niche_name", "vocab_size", "special_tokens", "model_params",
            "training_params", "sample_eval_prompts"]


def validate(cfg: dict) -> dict:
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"config is missing: {missing}")
    m, t = cfg["model_params"], cfg["training_params"]

    if m["d_model"] % m["n_heads"]:
        raise ValueError("d_model must be divisible by n_heads")
    if m["n_heads"] % m["n_kv_heads"]:
        raise ValueError("n_heads must be divisible by n_kv_heads")
    if (m["d_model"] // m["n_heads"]) % 2:
        raise ValueError("head size must be even for rotary embeddings")
    if not 256 < cfg["vocab_size"] <= 65535:
        raise ValueError("vocab_size must fit in uint16")

    # GTX 1080 (Pascal) guard rails.
    if t["amp_dtype"] != "float16":
        raise ValueError("amp_dtype must be float16: Pascal has no bfloat16 hardware")
    if not t["grad_scaler"]["enabled"]:
        raise ValueError("float16 training needs GradScaler enabled")
    if t["attention_backend"] not in ("mem_efficient", "math"):
        raise ValueError("attention_backend must be mem_efficient or math (no flash)")

    # PyYAML reads '3e-4' as a string, so catch that early.
    for k in ("learning_rate", "min_learning_rate", "weight_decay", "grad_clip"):
        if not isinstance(t[k], (int, float)):
            raise ValueError(f"training_params.{k} must be a number, write 0.0003 not 3e-4")

    toks = cfg["special_tokens"]
    if toks[:3] != BASE_TOKENS:
        raise ValueError(f"special_tokens must start with {BASE_TOKENS}")
    if len(set(toks)) != len(toks):
        raise ValueError("special_tokens has duplicates")
    for s in cfg["sample_eval_prompts"]:
        for tok in re.findall(r"<[A-Z_]+>", s["prompt"] + (s.get("expected") or "")):
            if tok not in toks:
                raise ValueError(f"sample prompt uses unknown token {tok}")
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None, source: str = "synthetic") -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"unknown config key: {key}")
        node[parts[-1]] = yaml.safe_load(value)
    cfg["data"]["source"] = source
    return validate(cfg)


def variant(cfg: dict) -> str:
    """Synthetic, real and mixed runs of a niche are kept in separate folders."""
    s = cfg["data"].get("source", "synthetic")
    return cfg["niche_name"] + ("" if s == "synthetic" else f"__{s}")


def run_dir(cfg: dict) -> Path:
    return ROOT / "runs" / cfg.get("run_name", variant(cfg))


def cache_dir(cfg: dict) -> Path:
    return ROOT / "data" / "cache" / variant(cfg)


def cli(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="path to a YAML file in configs/")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override, e.g. training_params.max_steps=200")
    p.add_argument("--source", choices=["synthetic", "real", "mixed"], default="synthetic",
                   help="which data to use; pass the same value to every command of a run")
    return p
