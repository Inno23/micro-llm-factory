"""Byte-level BPE. Every digit is its own token, which helps small models with arithmetic.

Needs tokenizers 0.22 or 0.23. Version 1.0.0 (December 2026) shipped without the training API.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

try:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
except ImportError as e:
    raise SystemExit('This tokenizers version cannot train. Run: python -m pip install "tokenizers>=0.22,<1"') from e


def train_tokenizer(texts: Iterable[str], vocab_size: int, special_tokens: list[str]) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"\d"), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=special_tokens, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tok


def load_tokenizer(path: Path) -> Tokenizer:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run data.prepare first.")
    return Tokenizer.from_file(str(path))
