"""Equal-compute scaling study: ~10M, ~25M and ~45M parameter models on edu_stem_tutor.

    python -m benchmarks.scaling_study                       (about 1 h 45 min on a GTX 1080)
    python -m benchmarks.scaling_study --minutes 4 --seeds 1 (quick look, wide intervals)
    python -m benchmarks.scaling_study --analyze-only        (redo the statistics and chart)

Design: every size is trained at three compute budgets (1/4, 1/2 and 1), with several seeds. Within a
budget, all sizes get the same training FLOPs, so bigger models take fewer steps. All sizes share
depth, head count, feed-forward ratio, tokenizer, data and learning-rate schedule.

Three sizes trained once would leave one degree of freedom, and a 95% interval too wide to use.
Crossing sizes with budgets and seeds gives 15 degrees of freedom at the defaults.

Model:  log(loss) = b0 + b1 log(parameters) + b2 log(training tokens) + error,  fitted by OLS.
At equal compute, tokens fall as 1/parameters, so the size exponent there is b1 - b2.
Finished runs are kept, so an interrupted study continues where it stopped.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from configs.schema import ROOT, cache_dir, load_config, validate
from model.transformer import ModelConfig, Transformer
from train.train import train

SIZES = {"10M": {"d_model": 240, "ffn_hidden": 1760}, "25M": {"d_model": 384, "ffn_hidden": 2816},
         "45M": {"d_model": 528, "ffn_hidden": 3872}}
BUDGETS = (0.25, 0.5, 1.0)
REF_TOK_PER_S = 26_000  # 25M model on the GTX 1080, from gpu_probe
REPORT = ROOT / "portfolio_report"
COLORS = {"10M": "#257de0", "25M": "#f47230", "45M": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def sized(cfg: dict, name: str) -> dict:
    c = copy.deepcopy(cfg)
    c["model_params"].update(SIZES[name])
    # Smaller micro-batches so the 45M model fits comfortably; the effective batch stays 48.
    c["training_params"].update(batch_size=16, grad_accum_steps=3)
    return validate(c)


def num_params(c: dict) -> int:
    with torch.device("meta"):
        return Transformer(ModelConfig.from_config(c)).num_params()


def flops_per_token(c: dict) -> float:
    """Training FLOPs per token: 6N for the weights plus 12*L*d*T for attention."""
    m = c["model_params"]
    return 6 * num_params(c) + 12 * m["n_layers"] * m["d_model"] * m["seq_len"]


def run_all(cfg: dict, minutes: float, seeds: int, store: Path) -> list[dict]:
    done = json.loads(store.read_text(encoding="utf-8")) if store.exists() else []
    have = {(r["size"], r["budget"], r["seed"], r["minutes"]) for r in done}
    full = minutes * 60 * REF_TOK_PER_S * flops_per_token(sized(cfg, "25M"))
    plan = [(s, b, k) for k in range(seeds) for b in BUDGETS for s in SIZES if (s, b, k, minutes) not in have]
    print(f"{len(plan)} runs to do, roughly {sum(b for _, b, _ in plan) * minutes:.0f} minutes on a GTX 1080")
    for i, (size, budget, seed) in enumerate(plan, 1):
        c = sized(cfg, size)
        t = c["training_params"]
        per_step = t["batch_size"] * t["grad_accum_steps"] * c["model_params"]["seq_len"]
        steps = max(10, round(budget * full / (flops_per_token(c) * per_step)))
        t.update(max_steps=steps, warmup_steps=max(1, steps // 10), eval_interval=steps, eval_batches=40,
                 log_interval=max(1, steps // 4), seed=1000 + seed)
        c["run_name"] = f"scaling/{size}_{budget}_{seed}"
        print(f"\n[{i}/{len(plan)}] {size}, budget {budget:g}, seed {seed}: {steps} steps")
        r = train(c, checkpoints=False)
        if r["step"] < steps:
            raise SystemExit("Stopped. Run the same command again to continue.")
        done.append({"size": size, "budget": budget, "seed": seed, "minutes": minutes, "params": r["params"],
                     "tokens": steps * per_step, "flops": steps * per_step * flops_per_token(c), "val_loss": r["best_val_loss"]})
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps(done, indent=2), encoding="utf-8")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return [r for r in done if r["minutes"] == minutes]


def fit(rows: list[dict]) -> dict:
    """OLS in log space, with t-based 95% confidence intervals."""
    X = np.column_stack([np.ones(len(rows)), np.log([r["params"] for r in rows]), np.log([r["tokens"] for r in rows])])
    y = np.log([r["val_loss"] for r in rows])
    df = len(y) - X.shape[1]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = res @ res / df
    cov = s2 * np.linalg.inv(X.T @ X)
    tq = stats.t.ppf(.975, df)

    def interval(c) -> dict:
        c = np.array(c, float)
        est, se = c @ beta, math.sqrt(c @ cov @ c)
        return {"estimate": est, "ci95": [est - tq * se, est + tq * se], "p": 2 * stats.t.sf(abs(est / se), df)}

    return {"n": len(y), "df": df, "r2": 1 - res @ res / ((y - y.mean()) ** 2).sum(), "beta": beta.tolist(),
            "cov": cov.tolist(), "t": tq, "size_at_fixed_tokens": interval([0, 1, 0]),
            "training_tokens": interval([0, 0, 1]), "size_at_equal_compute": interval([0, 1, -1])}


def chart(rows: list[dict], f: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    beta, cov = np.array(f["beta"]), np.array(f["cov"])
    ends = []
    for size, color in COLORS.items():
        pts = [r for r in rows if r["size"] == size]
        n, per_tok = pts[0]["params"], pts[0]["flops"] / pts[0]["tokens"]
        c = np.geomspace(min(r["flops"] for r in pts), max(r["flops"] for r in pts), 60)
        X = np.column_stack([np.ones(60), np.full(60, math.log(n)), np.log(c / per_tok)])
        mid, se = X @ beta, np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X))
        ax.fill_between(c, np.exp(mid - f["t"] * se), np.exp(mid + f["t"] * se), color=color, alpha=.15, lw=0)
        ax.plot(c, np.exp(mid), color=color, lw=2, label=f"{n / 1e6:.1f}M parameters")
        ax.scatter([r["flops"] for r in pts], [r["val_loss"] for r in pts], color=color, s=36, edgecolor="white", lw=1, zorder=3)
        ends.append((size, c[-1], math.exp(mid[-1])))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = sorted({round(r["flops"], -12) for r in rows if r["size"] == "25M"})
    ax.set_xticks(ticks, [f"{t / 1e15:.2g}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
    ax.set_title("Validation loss at equal training compute", loc="left", color=INK, fontsize=12)
    ax.set_xlabel("Training compute (petaFLOPs, log scale)", color=MUTED, fontsize=9)
    ax.set_ylabel("Validation loss (nats, log scale)", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, title="Dots: runs. Lines: fit. Bands: 95% CI of the mean",
              title_fontsize=8, alignment="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(rows: list[dict], f: dict, source: str, device: str) -> None:
    def line(label, k):
        r = f[k]
        return f"| {label} | {r['estimate']:+.3f} | {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f} | {r['p']:.2g} |"
    eq = f["size_at_equal_compute"]
    lo, hi = eq["ci95"]
    verdict = ("Bigger models did better at equal compute." if hi < 0 else "Smaller models did better at equal compute." if lo > 0
               else "The interval includes zero, so this study can't tell whether size helps at equal compute.")
    md = ["## Scaling study: edu_stem_tutor", "",
          f"{f['n']} independent training runs on {source} data ({device}): three model sizes, three compute budgets, "
          f"{len({r['seed'] for r in rows})} seed(s) each.", "",
          "![Validation loss at equal training compute](scaling_study.png)", "",
          "Fitted power law: loss = a x parameters^b1 x tokens^b2 (OLS on logs, "
          f"{f['df']} residual degrees of freedom, R^2 = {f['r2']:.3f}).", "",
          "| Exponent | Estimate | 95% CI | p |", "|---|---:|---|---:|",
          line("Model size, same number of tokens (b1)", "size_at_fixed_tokens"),
          line("Training tokens (b2)", "training_tokens"), line("Model size, equal compute (b1 - b2)", "size_at_equal_compute"),
          "", f"**{verdict}**", "", "Mean validation loss by budget:", "",
          "| Size | " + " | ".join(f"{b:g}x budget" for b in BUDGETS) + " |", "|---|" + "---:|" * len(BUDGETS)]
    for s in SIZES:
        cells = [f"{np.mean([r['val_loss'] for r in rows if r['size'] == s and r['budget'] == b]):.4f}" for b in BUDGETS]
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    md += ["", "Limits: three sizes over a 4x range, short runs, and one learning rate for all sizes. The fit has no term for the "
           "loss floor of the data, so don't extrapolate it. Seeds vary initialization and batch order, not the dataset."]
    REPORT.joinpath("scaling_study.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    REPORT.joinpath("scaling_study.json").write_text(json.dumps({"source": source, "device": device, "fit": f, "runs": rows}, indent=2), encoding="utf-8")
    print("\n".join(md[8:13]) + f"\n{verdict}\nSaved to {REPORT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs" / "edu_stem_tutor.yaml"))
    p.add_argument("--source", choices=["real", "synthetic", "mixed"], default="real",
                   help="real text is the default: generated examples hit their loss floor too quickly to show scaling")
    p.add_argument("--minutes", type=float, default=10, help="time for the largest budget, per run")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--analyze-only", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, source=a.source)
    store = ROOT / "runs" / "scaling" / f"results_{a.source}.json"
    if a.analyze_only:
        rows = [r for r in json.loads(store.read_text(encoding="utf-8")) if r["minutes"] == a.minutes]
    else:
        if not (cache_dir(cfg) / "tokenizer.json").exists():
            raise SystemExit(f"Run first: python -m data.prepare --config configs/edu_stem_tutor.yaml --source {a.source}")
        rows = run_all(cfg, a.minutes, a.seeds, store)
    fitted = fit(rows)
    chart(rows, fitted, REPORT / "scaling_study.png")
    write_report(rows, fitted, a.source, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU test run")
