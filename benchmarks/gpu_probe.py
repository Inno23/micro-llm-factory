"""Measure real training speed and peak VRAM on this GPU at several batch sizes.

    python -m benchmarks.gpu_probe --config configs/edu_stem_tutor.yaml
"""
from __future__ import annotations

import json
import time

import torch

from configs.schema import ROOT, cli, load_config
from model.transformer import ModelConfig, Transformer


def probe(cfg: dict, batch: int, steps: int = 8) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = Transformer(ModelConfig.from_config(cfg)).cuda().train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    L = cfg["model_params"]["seq_len"]
    x = torch.randint(0, cfg["vocab_size"], (batch, L), device="cuda")
    for i in range(steps + 2):
        if i == 2:  # skip warm-up steps
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = m(x, x)[1]
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {"batch_size": batch, "tok_per_s": round(steps * batch * L / (time.perf_counter() - t0)),
            "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}


if __name__ == "__main__":
    a = cli(__doc__).parse_args()
    cfg = load_config(a.config, a.set, a.source)
    if not torch.cuda.is_available():
        raise SystemExit("This probe needs a CUDA GPU.")
    rows = []
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    for b in (4, 8, 16, 24, 32, 48):
        try:
            rows.append(probe(cfg, b))
        except torch.cuda.OutOfMemoryError:
            print(f"batch {b}: out of memory")
            break
        print(rows[-1])
        if rows[-1]["peak_vram_gb"] > .9 * total:
            print("Stopping: more than 90% of VRAM in use. Windows slows down badly past this point.")
            break
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs" / "gpu_probe.json").write_text(
        json.dumps({"gpu": torch.cuda.get_device_name(0), "vram_gb": round(total, 1), "rows": rows}, indent=2), encoding="utf-8")
    steps, t = cfg["training_params"]["max_steps"], cfg["training_params"]
    match = [r for r in rows if r["batch_size"] == t["batch_size"]]
    if match:
        hours = steps * t["batch_size"] * t["grad_accum_steps"] * cfg["model_params"]["seq_len"] / match[0]["tok_per_s"] / 3600
        print(f"\nAt batch {t['batch_size']}, the full {steps:,}-step run would take about {hours:.1f} hours.")
