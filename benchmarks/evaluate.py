"""Score a trained model on held-out examples, with 95% Wilson confidence intervals.

    python -m benchmarks.evaluate --config configs/edu_stem_tutor.yaml --n 200
"""
from __future__ import annotations

import json
import math
import time

import torch

from configs.schema import cache_dir, cli, load_config, run_dir
from data.validators import check
from model.load import Generator
from train.train import val_loss


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def evaluate(cfg: dict, n_per_task: int = 200, device: str | None = None) -> dict:
    gen = Generator(cfg, device)
    # Puzzle prompts repeat, so sampling is needed to see more than one answer per prompt.
    temp = cfg["data"]["eval_temperature"]
    torch.manual_seed(0)
    by_task: dict[str, list[dict]] = {}
    for line in (cache_dir(cfg) / "test.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            d = json.loads(line)
            by_task.setdefault(d["task"], []).append(d)
    result = {"niche": cfg["niche_name"], "checkpoint_step": gen.step, "temperature": temp, "tasks": {}, "failures": []}
    if (cache_dir(cfg) / "test.tokens.bin").stat().st_size > 2 * (gen.cfg["model_params"]["seq_len"] + 1):
        result["test_loss"] = val_loss(gen.model, cfg | {"model_params": gen.cfg["model_params"]}, gen.device, "test")
        print(f"test loss {result['test_loss']:.4f}")
    gen.model.eval()
    start = time.perf_counter()
    for task, items in sorted(by_task.items()):
        items = items[:n_per_task]
        scores = []
        for d, out in zip(items, gen.many([d["prompt"] for d in items], temp)):
            r = check(cfg["niche_name"], d["prompt"], out, d["completion"])
            scores.append(r)
            if not r["correct"] and len(result["failures"]) < 20:
                result["failures"].append({"task": task, "prompt": d["prompt"], "output": out, "expected": d["completion"]})
        k, n = sum(s["correct"] for s in scores), len(scores)
        lo, hi = wilson(k, n)
        result["tasks"][task] = {"n": n, "correct": k / n, "ci95": [lo, hi],
                                 "valid_format": sum(s["valid"] for s in scores) / n,
                                 "field_accuracy": sum(s["field_acc"] for s in scores) / n}
        print(f"{task:18s} correct {k / n:6.1%}  95% CI [{lo:.1%}, {hi:.1%}]  valid {result['tasks'][task]['valid_format']:.1%}  n={n}")
    result["seconds"] = round(time.perf_counter() - start, 1)
    (run_dir(cfg) / "eval.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    p = cli(__doc__)
    p.add_argument("--n", type=int, default=200, help="held-out examples per task")
    a = p.parse_args()
    evaluate(load_config(a.config, a.set, a.source), a.n)
