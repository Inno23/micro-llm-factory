# Micro-LLM Factory: small models, careful statistics

**Ilyas Syed** | Statistics and Data Science, UCLA | ilyashsyed06@gmail.com

I trained nine language models of 25 million parameters from scratch on one 2016 graphics card (GTX 1080, 8 GB), then used experimental design and statistical tests to find out where they fail. Built with Claude as a coding assistant.

| Start here | What it shows |
|---|---|
| [CASE_STUDY.md](CASE_STUDY.md) | The full study: design, equations, intervals, tests and limits |
| [trading_audit/results/audit.md](trading_audit/results/audit.md) | A second project: sequential tests and bootstrap intervals on trading strategies |
| [ALL_RESULTS.md](ALL_RESULTS.md) | Every measurement, including the bad ones |

**Methods used:** Wilson and bootstrap intervals, McNemar's test, log-linear regression with a lack-of-fit test, paired designs over seeds, Holm correction, and a sequential probability ratio test.

## Findings

- At equal compute, **smaller models had lower loss** (18 runs, size exponent +0.086, 95% CI +0.080 to +0.092).
- **Muon** ended at a loss of 4.18 against 4.44 for AdamW after 600 steps (one seed), with 44% less optimizer memory.
- **Reinforcement learning (GRPO)** raised math sets fully right from 43.5% to 69.2%, and cut variety: distinct questions fell from 72% to 46%.
- In **2,098 adversarial tests**, code around the models stopped 1,693 of 1,696 bad answers. The models alone got only 38% of the answerable ones right.
- With three new seeds each, **Muon plus a mixture of experts** averaged 96.9% on SQL against 45.4% for the baseline. The short runs and small sample leave it unproven (p = 0.074 after correction).
- Applied to a paper-trading project, the same methods found that **no strategy clearly beat cash or Bitcoin** over 1,796 days of history.

![Validation loss for three model sizes at equal compute](figures/scaling_study.png)

## Accuracy, good and bad

| Model | Task | Test items | Fully right | 95% CI | Valid format |
|---|---|---:|---:|---:|---:|
| Dental notes | Dental shorthand to a visit note | 200 | 100.0% | 98.1 to 100.0% | 100.0% |
| E-commerce | Messy invoice to JSON | 200 | 98.5% | 95.7 to 99.5% | 99.5% |
| STEM tutor | Physics word problems | 182 | 44.0% | 36.9 to 51.2% | 100.0% |
| Freight | Bill of lading to JSON | 200 | 47.5% | 40.7 to 54.4% | 99.5% |
| Freight (public data) | Real goods description to customs code | 200 | 41.0% | 34.4 to 47.9% | 100.0% |
| CNC and PLC | Check G-code for faults | 200 | 100.0% | 98.1 to 100.0% | 100.0% |
| Insurance | Claim note to JSON | 200 | 89.5% | 84.5 to 93.0% | 100.0% |
| Insurance | Compare two repair estimates | 200 | 0.0% | 0.0 to 1.9% | 23.5% |
| SQL | SQL: joins | 200 | 100.0% | 98.1 to 100.0% | 100.0% |
| Vet notes | Vet shorthand to a visit note | 200 | 77.0% | 70.7 to 82.3% | 100.0% |

Except for the public-data row, these are synthetic items like the training data. They don't show performance on real customer documents.

## Messy documents

Fine-tuning on typos, odd spacing, page headers and chatter:

- **Dental notes:** 20% to 99% of messy documents fully right, 100% on clean ones
- **E-commerce:** 34% to 98% of messy documents fully right, 99% on clean ones
- **Freight:** 5% to 74% of messy documents fully right, 94% on clean ones
- **Vet notes:** 7% to 62% of messy documents fully right, 81% on clean ones
- **SQL:** 39% to 97% of messy documents fully right, 100% on clean ones

## Safety checks

Every model was attacked with broken scans, impossible values and hidden instructions. Plain code around each model checks its answer against the document.

![Red-team results for all nine models](figures/red_team_summary.png)

## Files

| Path | Contents |
|---|---|
| `figures/` | 20 charts |
| `data/` | The numbers behind the scaling study, the seed replication, the stress tests and the tokenizer comparison |
| `trading_audit/` | Code, data and results. Inside it, `python audit_strategies.py --live data/live_snapshot_2026-12-21.json` rebuilds the audit, and `python -m pytest check_audit.py` tests the statistics |
| [SEED_REPLICATION.md](SEED_REPLICATION.md) | Three-seed comparison with every test and its weakness |
| `configs/`, `data/`, `tokenizer/`, `model/`, `train/` | The training pipeline: one YAML file per model, data generators, tokenizer, Transformer and training loop |
| `benchmarks/` | Accuracy tests, GPU speed test and the 18-run scaling study |
| `vault/startup_kit/` | The guardrail checks and the stress tests run against them |

## Run it

Needs Python 3.11 and PyTorch (see `requirements.txt`).

    python -m data.prepare --config configs/edu_stem_tutor.yaml
    python -m train.train --config configs/edu_stem_tutor.yaml
    python -m benchmarks.evaluate --config configs/edu_stem_tutor.yaml

This is a trimmed copy of the project. Trained models are not included, so the stress-test script needs a model trained first and a local model server that is not in this copy.

Real text used: FineWeb-Edu (ODC-By 1.0), Shopify product catalogue (Apache-2.0), customs rulings (MIT). All dental and vet notes are invented. Not for clinical, legal, customs, insurance or investment decisions.
