"""Generate examples, split them, train the tokenizer and write token files.

    python -m data.prepare --config configs/edu_stem_tutor.yaml                  (generated examples)
    python -m data.prepare --config configs/edu_stem_tutor.yaml --source real    (public Hugging Face data)
    python -m data.prepare --config configs/edu_stem_tutor.yaml --source mixed   (both)
"""
from __future__ import annotations

import hashlib
import json
import random

import numpy as np

from configs.schema import ROOT, cache_dir, cli, load_config
from data.generators import TASKS
from data.real_sources import load_real
from tokenizer.bpe import train_tokenizer


def split_of(key: str) -> str:
    """Hash-based split: the same example always lands in the same split."""
    b = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    return "test" if b < 2 else "val" if b < 4 else "train"


def synthetic(cfg: dict) -> list[dict]:
    niche, want = cfg["niche_name"], cfg["data"]["synthetic_examples"]
    tasks = TASKS[niche]
    rng = random.Random(cfg["training_params"]["seed"])
    seen = {s["prompt"] + (s.get("expected") or "") for s in cfg["sample_eval_prompts"]}
    docs = []
    for name, fn in tasks.items():
        made = tries = 0
        while made < want // len(tasks) and tries < want * 3 // len(tasks):
            tries += 1
            p, c = fn(rng)
            if p + c in seen:
                continue
            seen.add(p + c)
            docs.append({"task": name, "prompt": p, "completion": c})
            made += 1
        print(f"  {name}: {made:,} unique examples")
    return docs


def own_data(cfg: dict) -> list[dict]:
    folder = ROOT / "data" / "raw" / cfg["niche_name"]
    files = sorted(folder.glob("*.jsonl")) if folder.exists() else []
    if files and not cfg["data"]["allow_own_data"]:
        raise SystemExit(f"{folder} has files, but data.allow_own_data is false for this niche. "
                         "Read the note in its config before changing that.")
    docs = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                docs.append({"task": f.stem, "prompt": d["prompt"], "completion": d["completion"]})
    return docs


def prepare(cfg: dict) -> dict:
    print(f"Preparing {cfg['niche_name']}")
    source = cfg["data"]["source"]
    docs = own_data(cfg)
    if source != "real":
        docs += synthetic(cfg)
    if source != "synthetic":
        docs += load_real(cfg)
    random.Random(cfg["training_params"]["seed"]).shuffle(docs)
    # Puzzle prompts are requests with many right answers, so they split on the whole
    # example. Everything else splits on the prompt, so no test prompt is ever trained on.
    whole = cfg["niche_name"] == "sunny_owl_puzzles"
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for d in docs:
        splits[split_of(d.get("group") or d["prompt"] + (d["completion"] if whole or not d["prompt"] else ""))].append(d)

    out = cache_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    tok = train_tokenizer((d["prompt"] + d["completion"] for d in splits["train"][:60_000]),
                          cfg["vocab_size"], cfg["special_tokens"])
    tok.save(str(out / "tokenizer.json"))
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    limit = cfg["model_params"]["seq_len"]
    score_all = cfg["training_params"]["loss_on"] == "all"
    stats = {"vocab_used": tok.get_vocab_size()}
    for name, items in splits.items():
        kept, n_tokens = [], 0
        with (out / f"{name}.tokens.bin").open("wb") as ft, (out / f"{name}.mask.bin").open("wb") as fm:
            for i in range(0, len(items), 1000):  # in chunks, to keep memory use low
                part = items[i:i + 1000]
                ps = tok.encode_batch([d["prompt"] for d in part], add_special_tokens=False)
                cs = tok.encode_batch([d["completion"] for d in part], add_special_tokens=False)
                ids, mask = [], []
                for d, p, c in zip(part, ps, cs):
                    seq = [bos, *p.ids, *c.ids, eos]
                    # Plain text may span several windows. Task examples must fit in one.
                    if d["prompt"] and len(seq) > limit:
                        continue
                    ids += seq
                    mask += [int(score_all)] * (len(p.ids) + 1) + [1] * (len(c.ids) + 1)
                    kept.append(d)
                np.array(ids, dtype=np.uint16).tofile(ft)
                np.array(mask, dtype=np.uint8).tofile(fm)
                n_tokens += len(ids)
        stats[name] = {"examples": len(kept), "tokens": n_tokens, "too_long": len(items) - len(kept)}
        if name == "test":
            # Plain text has no question to answer, so it is scored by test loss only.
            (out / "test.jsonl").write_text("\n".join(json.dumps(d) for d in kept if d["prompt"]), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    a = cli(__doc__).parse_args()
    prepare(load_config(a.config, a.set, a.source))
