"""Train one niche model with float16 autocast and GradScaler.

    python -m train.train --config configs/edu_stem_tutor.yaml
    python -m train.train --config configs/edu_stem_tutor.yaml --resume

Ctrl+C saves a checkpoint before exiting.
"""
from __future__ import annotations

import json
import math
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import yaml

from configs.schema import cache_dir, cli, load_config, run_dir
from model.transformer import ModelConfig, Transformer


def get_batch(split: str, cfg: dict, device: str, rng: np.random.Generator):
    d, L, B = cache_dir(cfg), cfg["model_params"]["seq_len"], cfg["training_params"]["batch_size"]
    ids = np.memmap(d / f"{split}.tokens.bin", dtype=np.uint16, mode="r")
    mask = np.memmap(d / f"{split}.mask.bin", dtype=np.uint8, mode="r")
    if len(ids) <= L + 1:
        raise SystemExit(f"{split} split is too small ({len(ids)} tokens). Raise data.synthetic_examples.")
    at = rng.integers(0, len(ids) - L - 1, size=B)
    x = torch.from_numpy(np.stack([ids[i:i + L] for i in at]).astype(np.int64))
    y = torch.from_numpy(np.stack([ids[i + 1:i + 1 + L] for i in at]).astype(np.int64))
    m = torch.from_numpy(np.stack([mask[i + 1:i + 1 + L] for i in at]).astype(bool))
    y[~m] = -100
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y


def lr_at(step: int, t: dict) -> float:
    if step < t["warmup_steps"]:
        return t["learning_rate"] * (step + 1) / t["warmup_steps"]
    p = min(1.0, (step - t["warmup_steps"]) / max(1, t["max_steps"] - t["warmup_steps"]))
    return t["min_learning_rate"] + .5 * (1 + math.cos(math.pi * p)) * (t["learning_rate"] - t["min_learning_rate"])


def keep_awake() -> None:
    """Ask Windows not to sleep while this process is running. Resets when it exits."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def amp_context(device: str):
    return torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext()


@torch.no_grad()
def val_loss(model, cfg, device, split: str = "val") -> float:
    model.eval()
    rng = np.random.default_rng(0)  # same batches every time, so values are comparable
    total = 0.0
    for _ in range(cfg["training_params"]["eval_batches"]):
        x, y = get_batch(split, cfg, device, rng)
        with amp_context(device):
            total += model(x, y)[1].item()
    model.train()
    return total / cfg["training_params"]["eval_batches"]


def train(cfg: dict, resume: bool = False, device: str | None = None, checkpoints: bool = True) -> dict:
    keep_awake()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t, out = cfg["training_params"], run_dir(cfg)
    if not (cache_dir(cfg) / "tokenizer.json").exists():
        raise SystemExit("No prepared data. Run: python -m data.prepare --config <your config>")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(t["seed"])
    model = Transformer(ModelConfig.from_config(cfg)).to(device)
    print(f"{cfg['niche_name']}: {model.num_params() / 1e6:.2f}M parameters on {device}")
    if device == "cpu":
        print("No CUDA GPU found: running in float32 on CPU. This is only useful for testing.")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": t["weight_decay"]},
                             {"params": rest, "weight_decay": 0.0}],
                            lr=t["learning_rate"], betas=tuple(t["betas"]))
    s = t["grad_scaler"]
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda", init_scale=s["init_scale"],
                                  growth_interval=s["growth_interval"])
    step, best = 0, float("inf")
    if resume:
        ck = torch.load(out / "last.pt", map_location=device, weights_only=True)
        if ck["config"]["model_params"] != cfg["model_params"]:
            raise SystemExit("The checkpoint has different model_params, so it can't be resumed.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        step, best = ck["step"], ck["best"]
        print(f"Resumed at step {step}")
    else:
        (out / "metrics.jsonl").write_text("", encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    rng = np.random.default_rng([t["seed"], step])

    def save(name: str, weights_only: bool = False) -> None:
        ck = {"model": model.state_dict(), "config": cfg, "step": step, "best": best}
        if not weights_only:
            ck |= {"opt": opt.state_dict(), "scaler": scaler.state_dict()}
        if not checkpoints:
            return
        tmp = out / (name + ".tmp")
        torch.save(ck, tmp)
        tmp.replace(out / name)  # never leaves a half-written checkpoint

    def log(row: dict) -> None:
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    model.train()
    tokens_per_step = t["batch_size"] * t["grad_accum_steps"] * cfg["model_params"]["seq_len"]
    clock, since, running = time.perf_counter(), 0, []
    try:
        while step < t["max_steps"]:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, t)
            loss_sum = 0.0
            for _ in range(t["grad_accum_steps"]):
                x, y = get_batch("train", cfg, device, rng)
                with amp_context(device):
                    loss = model(x, y)[1] / t["grad_accum_steps"]
                scaler.scale(loss).backward()
                loss_sum += loss.detach()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)  # skipped automatically when float16 gradients overflow
            scaler.update()
            opt.zero_grad(set_to_none=True)
            running.append(loss_sum)
            step += 1
            since += 1

            if step % t["log_interval"] == 0 or step == t["max_steps"]:
                tl = torch.stack(running).mean().item()
                if not math.isfinite(tl):
                    raise SystemExit("Loss is not finite. Lower learning_rate and resume from best.pt.")
                now = time.perf_counter()
                row = {"step": step, "train_loss": tl, "lr": lr_at(step - 1, t),
                       "tok_per_s": round(tokens_per_step * since / (now - clock)), "loss_scale": scaler.get_scale()}
                if device == "cuda":
                    row["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                log(row)
                print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
                clock, since, running = now, 0, []
            if step % t["eval_interval"] == 0 or step == t["max_steps"]:
                v = val_loss(model, cfg, device)
                log({"step": step, "val_loss": v})
                print(f"step {step}  val_loss {v:.4f}{'  (best)' if v < best else ''}")
                if v < best:
                    best = v
                    save("best.pt", weights_only=True)
                save("last.pt")
                clock = time.perf_counter()  # keep evaluation time out of tok_per_s
                since = 0
                running = []
    except KeyboardInterrupt:
        save("last.pt")
        print(f"\nStopped at step {step}. Continue with --resume.")
    return {"step": step, "best_val_loss": best, "params": model.num_params()}


if __name__ == "__main__":
    p = cli(__doc__)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    train(load_config(a.config, a.set, a.source), a.resume)
